import math
import torch
import torch.nn as nn


def _safe_pad_mask(pad_mask: torch.Tensor) -> torch.Tensor:
    """Đảm bảo không có hàng nào bị mask toàn bộ True (tránh NaN trong softmax của MultiheadAttention)."""
    if pad_mask is None:
        return None
    all_masked = pad_mask.all(dim=1)
    if all_masked.any():
        pad_mask = pad_mask.clone()
        pad_mask[all_masked, 0] = False
    return pad_mask


class PositionalEncoding(nn.Module):
    """Nhúng vị trí (Sinusoidal Positional Encoding) cho chuỗi đặc trưng thời gian."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 3000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            x = x[:, : self.pe.size(1), :]
            seq_len = x.size(1)
        return self.dropout(x + self.pe[:, :seq_len, :])


class AttentionPooling(nn.Module):
    """Attention Pooling có trọng số học được theo bước thời gian (nhấn mạnh từ khóa / khung hình biểu cảm)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor = None) -> torch.Tensor:
        scores = self.scorer(x).squeeze(-1)  # (B, L)
        if pad_mask is not None:
            safe_mask = _safe_pad_mask(pad_mask)
            scores = scores.masked_fill(safe_mask, -1e4)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # (B, L, 1)
        return (x * weights).sum(dim=1)


class CrossModalTransformerLayer(nn.Module):
    """Một tầng Pre-LN Cross-Modal Transformer (Query từ phương thức đích, Key/Value từ phương thức nguồn)."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int = 256, dropout: float = 0.2):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop_attn = nn.Dropout(dropout)

        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, key_value: torch.Tensor, kv_padding_mask: torch.Tensor = None) -> torch.Tensor:
        q = self.norm_q(query)
        kv = self.norm_kv(key_value)
        safe_mask = _safe_pad_mask(kv_padding_mask)
        attn_out, _ = self.cross_attn(query=q, key=kv, value=kv, key_padding_mask=safe_mask, need_weights=False)
        x = query + self.drop_attn(attn_out)
        return x + self.ffn(self.norm_ffn(x))


class CrossModalTransformerEncoder(nn.Module):
    """Chồng nhiều tầng CrossModalTransformerLayer cho một luồng tương tác chéo."""

    def __init__(self, d_model: int, num_heads: int, num_layers: int, d_ff: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(
            [CrossModalTransformerLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor, kv_padding_mask: torch.Tensor = None) -> torch.Tensor:
        x = query
        for layer in self.layers:
            x = layer(x, key_value, kv_padding_mask=kv_padding_mask)
        return self.final_norm(x)


class TemporalSelfAttentionBlock(nn.Module):
    """Khối Pre-LN Self-Attention tổng hợp ngữ cảnh nội tại theo thời gian."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor = None) -> torch.Tensor:
        safe_mask = _safe_pad_mask(pad_mask)
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=safe_mask, need_weights=False)
        x = x + self.drop(attn_out)
        return x + self.ffn(self.norm2(x))
