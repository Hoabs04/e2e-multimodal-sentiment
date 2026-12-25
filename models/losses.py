import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalInfoNCELoss(nn.Module):
    """Học tương phản tự giám sát đối xứng giữa 3 phương thức (Text - Audio - Visual) của cùng một mẫu."""

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def _pair_infonce(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        logits = torch.matmul(z1, z2.T) / self.temperature
        labels = torch.arange(z1.size(0), device=z1.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    def forward(self, z_t: torch.Tensor, z_a: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        if z_t.size(0) < 2:
            return torch.tensor(0.0, device=z_t.device)
        return (self._pair_infonce(z_t, z_a) + self._pair_infonce(z_t, z_v) + self._pair_infonce(z_a, z_v)) / 3.0


class SupervisedContrastiveLoss(nn.Module):
    """Supervised Contrastive Loss có lọc biên trung tính (neutral_margin) kéo cụm mẫu rõ cực tính."""

    def __init__(self, temperature: float = 0.1, neutral_margin: float = 0.35):
        super().__init__()
        self.temperature = temperature
        self.neutral_margin = neutral_margin

    def forward(self, features: torch.Tensor, sentiment_targets: torch.Tensor, emotion_targets: torch.Tensor = None) -> torch.Tensor:
        batch_size = features.size(0)
        if batch_size < 2:
            return torch.tensor(0.0, device=features.device)

        z = F.normalize(features, dim=-1)
        sim = torch.matmul(z, z.T) / self.temperature
        sim_max, _ = torch.max(sim, dim=1, keepdim=True)
        logits = sim - sim_max.detach()

        pol = (sentiment_targets > 0).long()
        pos_mask = torch.eq(pol.unsqueeze(1), pol.unsqueeze(0)).float()

        if self.neutral_margin > 0:
            clear_mask = (sentiment_targets.abs() >= self.neutral_margin).float()
            pos_mask = pos_mask * (clear_mask.unsqueeze(1) * clear_mask.unsqueeze(0))

        if emotion_targets is not None and emotion_targets.sum() > 0:
            emo_bin = (emotion_targets > 0.5).float()
            shared_emo = (torch.matmul(emo_bin, emo_bin.T) > 0).float()
            has_any_emo = (emo_bin.sum(dim=1, keepdim=True) > 0).float()
            both_have_emo = has_any_emo * has_any_emo.T
            pos_mask = pos_mask * (shared_emo * both_have_emo + (1.0 - both_have_emo))

        self_mask = torch.eye(batch_size, device=features.device)
        pos_mask = pos_mask * (1.0 - self_mask)
        denom_mask = 1.0 - self_mask

        exp_logits = torch.exp(logits) * denom_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp(min=1e-8))

        pos_counts = pos_mask.sum(dim=1)
        valid_anchors = pos_counts > 0
        if not torch.any(valid_anchors):
            return torch.tensor(0.0, device=features.device)

        mean_log_prob_pos = (pos_mask[valid_anchors] * log_prob[valid_anchors]).sum(dim=1) / pos_counts[valid_anchors]
        return -mean_log_prob_pos.mean()


class HybridMultimodalLoss(nn.Module):
    """
    Hàm mất mát lai tối ưu đồng thời sai số hồi quy (MAE) và ranh giới phân loại (Acc-2 / F1):
      L = L1(Sentiment) + aux_cls_weight * BCE(Polarity, y != 0) + alpha_emo * BCE(Emotion)
          + lambda_cl * (InfoNCE + beta_supcon * SupCon)
    """

    def __init__(
        self,
        aux_cls_weight: float = 0.3,
        alpha_emo: float = 0.5,
        lambda_cl: float = 0.15,
        beta_supcon: float = 1.0,
        temperature: float = 0.1,
        supcon_margin: float = 0.35,
    ):
        super().__init__()
        self.aux_cls_weight = aux_cls_weight
        self.alpha_emo = alpha_emo
        self.lambda_cl = lambda_cl
        self.beta_supcon = beta_supcon

        self.sent_loss_fn = nn.L1Loss()
        self.pol_loss_fn = nn.BCEWithLogitsLoss()
        self.emo_loss_fn = nn.BCEWithLogitsLoss()
        self.infonce_fn = CrossModalInfoNCELoss(temperature=temperature)
        self.supcon_fn = SupervisedContrastiveLoss(temperature=temperature, neutral_margin=supcon_margin)

    def forward(self, outputs: dict, sentiment_targets: torch.Tensor, emotion_targets: torch.Tensor, has_emotion: bool = False):
        dev = sentiment_targets.device
        pred_sent = outputs["sentiment_pred"].squeeze(-1)
        loss_sent = self.sent_loss_fn(pred_sent, sentiment_targets)

        # Nhánh phân cực phụ trợ trên các mẫu non-zero (trực tiếp cải thiện Acc-2 và F1)
        non_zero = sentiment_targets != 0
        if self.aux_cls_weight > 0 and "polarity_logit" in outputs and torch.any(non_zero):
            pol_logits = outputs["polarity_logit"].squeeze(-1)[non_zero]
            pol_targets = (sentiment_targets[non_zero] > 0).float()
            loss_pol = self.pol_loss_fn(pol_logits, pol_targets)
        else:
            loss_pol = torch.tensor(0.0, device=dev)

        loss_emo = (
            self.emo_loss_fn(outputs["emotion_logits"], emotion_targets)
            if (self.alpha_emo > 0 and has_emotion)
            else torch.tensor(0.0, device=dev)
        )

        loss_task = loss_sent + self.aux_cls_weight * loss_pol + self.alpha_emo * loss_emo

        if self.lambda_cl > 0:
            loss_infonce = (
                self.infonce_fn(outputs["z_t"], outputs["z_a"], outputs["z_v"])
                if "z_t" in outputs
                else torch.tensor(0.0, device=dev)
            )
            loss_supcon = (
                self.supcon_fn(outputs["z_fused"], sentiment_targets, emotion_targets if has_emotion else None)
                if ("z_fused" in outputs and self.beta_supcon > 0)
                else torch.tensor(0.0, device=dev)
            )
            loss_cl = loss_infonce + self.beta_supcon * loss_supcon
        else:
            loss_infonce = torch.tensor(0.0, device=dev)
            loss_supcon = torch.tensor(0.0, device=dev)
            loss_cl = torch.tensor(0.0, device=dev)

        total = loss_task + self.lambda_cl * loss_cl
        return total, {
            "loss_total": float(total.item()),
            "loss_sent": float(loss_sent.item()),
            "loss_pol": float(loss_pol.item()),
            "loss_emo": float(loss_emo.item()),
            "loss_infonce": float(loss_infonce.item()),
            "loss_supcon": float(loss_supcon.item()),
        }
