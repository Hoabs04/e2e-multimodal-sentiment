import torch
import torch.nn as nn

from models.layers import (
    AttentionPooling,
    CrossModalTransformerEncoder,
    PositionalEncoding,
    TemporalSelfAttentionBlock,
)


_HF_CONFIG_CACHE = {}


def _load_hf_config(cls, name: str):
    key = (cls.__name__, name)
    if key not in _HF_CONFIG_CACHE:
        try:
            _HF_CONFIG_CACHE[key] = cls.from_pretrained(name, local_files_only=True)
        except Exception:
            _HF_CONFIG_CACHE[key] = cls.from_pretrained(name)
    return _HF_CONFIG_CACHE[key]


class ProjectionHead(nn.Module):
    """MLP Projection Head cho nhánh Học tương phản (Deep InfoNCE & SupCon)."""

    def __init__(self, in_dim: int, proj_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RawTextEncoder(nn.Module):
    """Mã hóa câu văn bản thô bằng RoBERTa / BERT (fine-tune tầng trên) hoặc tiny-local khi test offline."""

    def __init__(self, backbone_name: str, d_model: int, freeze_layers: int = 6, dropout: float = 0.2, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone_name
        if backbone_name == "tiny-local":
            self.embed = nn.Embedding(4096, d_model, padding_idx=0)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=dropout, batch_first=True
            )
            self.local_enc = nn.TransformerEncoder(enc_layer, num_layers=1)
            self.proj = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout))
            self.hf_model = None
        else:
            from transformers import AutoConfig, AutoModel
            if pretrained:
                self.hf_model = AutoModel.from_pretrained(backbone_name)
            else:
                hf_cfg = _load_hf_config(AutoConfig, backbone_name)
                self.hf_model = AutoModel.from_config(hf_cfg)
            hidden_sz = self.hf_model.config.hidden_size
            self._freeze_bottom_layers(freeze_layers)
            self.proj = nn.Sequential(
                nn.LayerNorm(hidden_sz),
                nn.Dropout(dropout),
                nn.Linear(hidden_sz, d_model),
                nn.LayerNorm(d_model),
            )

    def _freeze_bottom_layers(self, freeze_layers: int):
        if freeze_layers <= 0 or self.hf_model is None:
            return
        if hasattr(self.hf_model, "embeddings"):
            for p in self.hf_model.embeddings.parameters():
                p.requires_grad = False
        encoder = getattr(self.hf_model, "encoder", None)
        if encoder is not None and hasattr(encoder, "layer"):
            for layer in encoder.layer[:freeze_layers]:
                for p in layer.parameters():
                    p.requires_grad = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pad_mask = attention_mask == 0
        if self.hf_model is not None:
            out = self.hf_model(input_ids=input_ids, attention_mask=attention_mask)
            seq = self.proj(out.last_hidden_state)
        else:
            x = self.embed(input_ids)
            seq = self.proj(self.local_enc(x, src_key_padding_mask=pad_mask))
        return seq, pad_mask


class RawAudioEncoder(nn.Module):
    """Mã hóa sóng âm thô 16kHz bằng Pretrained Wav2Vec2 (fine-tune) hoặc CNN 1D trực tiếp trên waveform."""

    def __init__(self, backbone_name: str, d_model: int, freeze_layers: int = 6, dropout: float = 0.2, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone_name
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        if backbone_name in ("tiny-local", "mel-cnn"):
            self.hf_model = None
            # Tổng stride = 5 * 4 * 4 = 80 (16kHz -> 200 frames/giây)
            self.wave_cnn = nn.Sequential(
                nn.Conv1d(1, 64, kernel_size=10, stride=5, padding=3),
                nn.GELU(),
                nn.GroupNorm(8, 64),
                nn.Conv1d(64, 128, kernel_size=8, stride=4, padding=2),
                nn.GELU(),
                nn.GroupNorm(8, 128),
                nn.Conv1d(128, d_model, kernel_size=4, stride=4, padding=0),
                nn.GELU(),
            )
            self.proj = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout))
        else:
            from transformers import Wav2Vec2Config, Wav2Vec2Model
            if pretrained:
                self.hf_model = Wav2Vec2Model.from_pretrained(backbone_name)
            else:
                hf_cfg = _load_hf_config(Wav2Vec2Config, backbone_name)
                self.hf_model = Wav2Vec2Model(hf_cfg)
            if hasattr(self.hf_model, "feature_extractor"):
                self.hf_model.feature_extractor._freeze_parameters()
            encoder = getattr(self.hf_model, "encoder", None)
            if encoder is not None and hasattr(encoder, "layers") and freeze_layers > 0:
                for layer in encoder.layers[:freeze_layers]:
                    for p in layer.parameters():
                        p.requires_grad = False
            hidden_sz = self.hf_model.config.hidden_size
            self.proj = nn.Sequential(
                nn.LayerNorm(hidden_sz),
                nn.Dropout(dropout),
                nn.Linear(hidden_sz, d_model),
                nn.LayerNorm(d_model),
            )

    def forward(self, waveforms: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.hf_model is not None:
            out = self.hf_model(input_values=waveforms, attention_mask=attention_mask)
            seq = self.proj(out.last_hidden_state)
            feat_len = seq.size(1)
            if hasattr(self.hf_model, "_get_feature_vector_attention_mask"):
                feat_attn = self.hf_model._get_feature_vector_attention_mask(feat_len, attention_mask)
                pad_mask = ~feat_attn.bool()
            else:
                pad_mask = torch.zeros((seq.size(0), feat_len), dtype=torch.bool, device=seq.device)
            return seq, pad_mask

        # Chế độ 1D-CNN trực tiếp trên waveform
        x = self.wave_cnn(waveforms.unsqueeze(1)).transpose(1, 2)  # (B, L_a, d_model)
        seq = self.pos_enc(self.proj(x))
        feat_len = seq.size(1)
        valid_ratios = attention_mask.float().mean(dim=1)  # (B,)
        valid_frames = (valid_ratios * feat_len).long().clamp(min=1)
        idx = torch.arange(feat_len, device=seq.device).unsqueeze(0)
        pad_mask = idx >= valid_frames.unsqueeze(1)
        return seq, pad_mask


class RawVisualEncoder(nn.Module):
    """Mã hóa chuỗi khung hình video RGB (B, F, 3, H, W) bằng ResNet18 / MobileNetV3 hoặc CNN 2D nhẹ."""

    def __init__(self, backbone_name: str, d_model: int, freeze_stages: int = 2, dropout: float = 0.2, pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone_name
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        if backbone_name == "tiny-local":
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
            )
            feat_dim = 128
        elif backbone_name == "mobilenet_v3_small":
            from torchvision import models
            net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
            if freeze_stages > 0:
                for p in net.features[:4].parameters():
                    p.requires_grad = False
            self.cnn = nn.Sequential(net.features, net.avgpool, nn.Flatten())
            feat_dim = 576
        else:
            from torchvision import models
            net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            if freeze_stages >= 1:
                for m in (net.conv1, net.bn1, net.layer1):
                    for p in m.parameters():
                        p.requires_grad = False
            if freeze_stages >= 2:
                for p in net.layer2.parameters():
                    p.requires_grad = False
            self.cnn = nn.Sequential(
                net.conv1, net.bn1, net.relu, net.maxpool,
                net.layer1, net.layer2, net.layer3, net.layer4,
                net.avgpool, nn.Flatten(),
            )
            feat_dim = 512

        self.proj = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, frames: torch.Tensor, video_pad_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, f, c, h, w = frames.shape
        flat = frames.view(b * f, c, h, w)
        feats = self.cnn(flat).view(b, f, -1)
        seq = self.pos_enc(self.proj(feats))
        return seq, video_pad_mask


class EndToEndRawMultimodalModel(nn.Module):
    """
    Mô hình End-to-End nhận trực tiếp Văn bản thô + Sóng âm thô 16kHz + Khung hình Video RGB,
    kết hợp 6-Stream Cross-Modal Transformer + Attention Pooling + Deep InfoNCE & SupCon.
    """

    def __init__(
        self,
        text_backbone: str = "roberta-base",
        audio_backbone: str = "facebook/wav2vec2-base",
        visual_backbone: str = "resnet18",
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        num_emotions: int = 6,
        proj_dim: int = 64,
        dropout: float = 0.3,
        input_dropout: float = 0.15,
        modality_dropout: float = 0.15,
        freeze_text_layers: int = 6,
        freeze_audio_layers: int = 6,
        freeze_visual_stages: int = 2,
        deep_infonce: bool = True,
        mode: str = "multimodal",
        pretrained: bool = True,
    ):
        super().__init__()
        assert mode in {"multimodal", "text_only", "audio_only", "visual_only"}
        self.mode = mode
        self.d_model = d_model
        self.modality_dropout = modality_dropout
        self.deep_infonce = deep_infonce
        self.in_drop = nn.Dropout(input_dropout) if input_dropout > 0 else nn.Identity()

        if mode in ("multimodal", "text_only"):
            self.text_encoder = RawTextEncoder(text_backbone, d_model, freeze_text_layers, dropout, pretrained=pretrained)
        else:
            self.text_encoder = None

        if mode in ("multimodal", "audio_only"):
            self.audio_encoder = RawAudioEncoder(audio_backbone, d_model, freeze_audio_layers, dropout, pretrained=pretrained)
        else:
            self.audio_encoder = None

        if mode in ("multimodal", "visual_only"):
            self.visual_encoder = RawVisualEncoder(visual_backbone, d_model, freeze_visual_stages, dropout, pretrained=pretrained)
        else:
            self.visual_encoder = None

        if mode == "multimodal":
            self.cm_a2t = CrossModalTransformerEncoder(d_model, num_heads, num_layers, d_model * 2, dropout)
            self.cm_v2t = CrossModalTransformerEncoder(d_model, num_heads, num_layers, d_model * 2, dropout)
            self.cm_t2a = CrossModalTransformerEncoder(d_model, num_heads, num_layers, d_model * 2, dropout)
            self.cm_v2a = CrossModalTransformerEncoder(d_model, num_heads, num_layers, d_model * 2, dropout)
            self.cm_t2v = CrossModalTransformerEncoder(d_model, num_heads, num_layers, d_model * 2, dropout)
            self.cm_a2v = CrossModalTransformerEncoder(d_model, num_heads, num_layers, d_model * 2, dropout)

            self.merge_t = nn.Linear(d_model * 2, d_model)
            self.merge_a = nn.Linear(d_model * 2, d_model)
            self.merge_v = nn.Linear(d_model * 2, d_model)

        self.self_attn_t = TemporalSelfAttentionBlock(d_model, num_heads, d_model * 2, dropout)
        self.self_attn_a = TemporalSelfAttentionBlock(d_model, num_heads, d_model * 2, dropout)
        self.self_attn_v = TemporalSelfAttentionBlock(d_model, num_heads, d_model * 2, dropout)

        self.pool_t = AttentionPooling(d_model)
        self.pool_a = AttentionPooling(d_model)
        self.pool_v = AttentionPooling(d_model)

        self.cl_proj_t = ProjectionHead(d_model, proj_dim=proj_dim)
        self.cl_proj_a = ProjectionHead(d_model, proj_dim=proj_dim)
        self.cl_proj_v = ProjectionHead(d_model, proj_dim=proj_dim)
        self.cl_proj_fused = ProjectionHead(d_model, proj_dim=proj_dim)

        fusion_dim = d_model * 3 if mode == "multimodal" else d_model
        self.fusion_norm = nn.LayerNorm(fusion_dim)
        self.shared_mlp = nn.Sequential(
            nn.Linear(fusion_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.sentiment_head = nn.Linear(d_model, 1)
        self.polarity_head = nn.Linear(d_model, 1)
        self.emotion_head = nn.Linear(d_model, num_emotions)

    def get_parameter_groups(self, backbone_lr: float, head_lr: float, weight_decay: float) -> list[dict]:
        """Tách nhóm tham số Differential LR: Pretrained Backbones dùng LR nhỏ, Cross-Modal & Heads dùng LR lớn hơn."""
        backbone_ids = set()
        for enc in (self.text_encoder, self.audio_encoder, self.visual_encoder):
            if enc is None:
                continue
            for sub_name in ("hf_model", "cnn", "wave_cnn", "local_enc", "embed"):
                sub = getattr(enc, sub_name, None)
                if sub is not None:
                    for p in sub.parameters():
                        backbone_ids.add(id(p))

        no_decay_terms = ("bias", "LayerNorm.weight", "norm")
        groups = [
            {"params": [], "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": [], "lr": backbone_lr, "weight_decay": 0.0},
            {"params": [], "lr": head_lr, "weight_decay": weight_decay},
            {"params": [], "lr": head_lr, "weight_decay": 0.0},
        ]

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            is_bb = id(param) in backbone_ids
            no_wd = any(nd in name for nd in no_decay_terms) or param.ndim < 2
            idx = (0 if not no_wd else 1) if is_bb else (2 if not no_wd else 3)
            groups[idx]["params"].append(param)

        return [g for g in groups if len(g["params"]) > 0]

    def _apply_modality_dropout(self, pool_t: torch.Tensor, pool_a: torch.Tensor, pool_v: torch.Tensor, batch: dict):
        """Ẩn đặc trưng của kênh bị thiếu thực tế (ví dụ demo chỉ nhập text) hoặc ngẫu nhiên lúc train."""
        b = pool_t.size(0)
        dev = pool_t.device
        keep_a = batch.get("audio_has_signal", torch.ones(b, dtype=torch.bool, device=dev)).to(dev).float().unsqueeze(-1)
        keep_v = batch.get("video_has_signal", torch.ones(b, dtype=torch.bool, device=dev)).to(dev).float().unsqueeze(-1)

        if self.training and self.modality_dropout > 0:
            drop_a = (torch.rand((b, 1), device=dev) > self.modality_dropout).float()
            drop_v = (torch.rand((b, 1), device=dev) > self.modality_dropout).float()
            keep_a = keep_a * drop_a
            keep_v = keep_v * drop_v

        return pool_t, pool_a * keep_a, pool_v * keep_v

    def forward(self, batch: dict) -> dict:
        if self.mode == "text_only":
            x_t, m_t = self.text_encoder(batch["text_input_ids"], batch["text_attention_mask"])
            x_t = self.in_drop(x_t)
            rep = self.pool_t(self.self_attn_t(x_t, m_t), m_t)
            feat = self.shared_mlp(self.fusion_norm(rep))
            return {
                "sentiment_pred": self.sentiment_head(feat),
                "polarity_logit": self.polarity_head(feat),
                "emotion_logits": self.emotion_head(feat),
                "fusion_feat": feat,
                "z_fused": self.cl_proj_fused(feat),
            }

        if self.mode == "audio_only":
            x_a, m_a = self.audio_encoder(batch["audio_waveforms"], batch["audio_attention_mask"])
            x_a = self.in_drop(x_a)
            rep = self.pool_a(self.self_attn_a(x_a, m_a), m_a)
            feat = self.shared_mlp(self.fusion_norm(rep))
            return {
                "sentiment_pred": self.sentiment_head(feat),
                "polarity_logit": self.polarity_head(feat),
                "emotion_logits": self.emotion_head(feat),
                "fusion_feat": feat,
                "z_fused": self.cl_proj_fused(feat),
            }

        if self.mode == "visual_only":
            x_v, m_v = self.visual_encoder(batch["video_frames"], batch["video_pad_mask"])
            x_v = self.in_drop(x_v)
            rep = self.pool_v(self.self_attn_v(x_v, m_v), m_v)
            feat = self.shared_mlp(self.fusion_norm(rep))
            return {
                "sentiment_pred": self.sentiment_head(feat),
                "polarity_logit": self.polarity_head(feat),
                "emotion_logits": self.emotion_head(feat),
                "fusion_feat": feat,
                "z_fused": self.cl_proj_fused(feat),
            }

        # Chế độ Multimodal 6-Stream đầy đủ
        x_t, m_t = self.text_encoder(batch["text_input_ids"], batch["text_attention_mask"])
        x_a, m_a = self.audio_encoder(batch["audio_waveforms"], batch["audio_attention_mask"])
        x_v, m_v = self.visual_encoder(batch["video_frames"], batch["video_pad_mask"])

        x_t, x_a, x_v = self.in_drop(x_t), self.in_drop(x_a), self.in_drop(x_v)

        z_a2t, z_v2t = self.cm_a2t(x_t, x_a, m_a), self.cm_v2t(x_t, x_v, m_v)
        z_t2a, z_v2a = self.cm_t2a(x_a, x_t, m_t), self.cm_v2a(x_a, x_v, m_v)
        z_t2v, z_a2v = self.cm_t2v(x_v, x_t, m_t), self.cm_a2v(x_v, x_a, m_a)

        h_t = self.self_attn_t(self.merge_t(torch.cat([z_a2t, z_v2t], dim=-1)), m_t)
        h_a = self.self_attn_a(self.merge_a(torch.cat([z_t2a, z_v2a], dim=-1)), m_a)
        h_v = self.self_attn_v(self.merge_v(torch.cat([z_t2v, z_a2v], dim=-1)), m_v)

        pool_t = self.pool_t(h_t, m_t)
        pool_a = self.pool_a(h_a, m_a)
        pool_v = self.pool_v(h_v, m_v)

        if self.deep_infonce:
            z_t, z_a, z_v = self.cl_proj_t(pool_t), self.cl_proj_a(pool_a), self.cl_proj_v(pool_v)
        else:
            z_t = self.cl_proj_t(self.pool_t(x_t, m_t))
            z_a = self.cl_proj_a(self.pool_a(x_a, m_a))
            z_v = self.cl_proj_v(self.pool_v(x_v, m_v))

        pool_t, pool_a, pool_v = self._apply_modality_dropout(pool_t, pool_a, pool_v, batch)
        fused = torch.cat([pool_t, pool_a, pool_v], dim=-1)
        feat = self.shared_mlp(self.fusion_norm(fused))

        return {
            "sentiment_pred": self.sentiment_head(feat),
            "polarity_logit": self.polarity_head(feat),
            "emotion_logits": self.emotion_head(feat),
            "fusion_feat": feat,
            "z_t": z_t,
            "z_a": z_a,
            "z_v": z_v,
            "z_fused": self.cl_proj_fused(feat),
        }
