import math
import os
import time
import numpy as np
import torch

from training.metrics import compute_metrics
from visualization.plot_metrics import plot_training_curves, plot_confusion_matrix, plot_tsne


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def _build_warmup_cosine_lambda(total_steps: int, warmup_steps: int, min_ratio: float = 0.05):
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return lr_lambda


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device, has_emotion: bool = False, use_amp: bool = False):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_sent_preds, all_sent_targets = [], []
    all_emo_probs, all_emo_targets = [], []
    all_feats = []
    amp_enabled = bool(use_amp and device.type == "cuda")

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            outputs = model(batch)
            loss, _ = criterion(outputs, batch["sentiment"], batch["emotion"], has_emotion=has_emotion)
        total_loss += float(loss.item())
        n_batches += 1

        # Pha trộn nhẹ điểm hồi quy với xác suất phân cực để ổn định dấu quanh ngưỡng 0
        reg_pred = outputs["sentiment_pred"].squeeze(-1)
        if "polarity_logit" in outputs:
            pol_sign = torch.tanh(outputs["polarity_logit"].squeeze(-1)) * 0.15
            blended_pred = reg_pred + pol_sign
        else:
            blended_pred = reg_pred

        all_sent_preds.append(blended_pred.cpu().numpy())
        all_sent_targets.append(batch["sentiment"].cpu().numpy())
        all_emo_probs.append(torch.sigmoid(outputs["emotion_logits"]).cpu().numpy())
        all_emo_targets.append(batch["emotion"].cpu().numpy())
        all_feats.append(outputs["fusion_feat"].cpu().numpy())

    sent_preds = np.concatenate(all_sent_preds, axis=0)
    sent_targets = np.concatenate(all_sent_targets, axis=0)
    emo_probs = np.concatenate(all_emo_probs, axis=0)
    emo_targets = np.concatenate(all_emo_targets, axis=0)
    feats = np.concatenate(all_feats, axis=0)

    metrics = compute_metrics(sent_preds, sent_targets, emo_probs, emo_targets, has_emotion=has_emotion)
    metrics["loss"] = total_loss / max(1, n_batches)
    return metrics, sent_preds, sent_targets, feats


class EndToEndMultimodalTrainer:
    """
    Huấn luyện End-to-End từ dữ liệu thô trên GPU Colab Pro:
    Differential LR AdamW + Linear Warmup Cosine LR + Gradient Accumulation + AMP.
    """

    def __init__(self, model, criterion, cfg, device, logger, has_emotion: bool = False):
        self.model = model
        self.criterion = criterion
        self.cfg = cfg
        self.device = device
        self.logger = logger
        self.has_emotion = has_emotion
        self.use_amp = bool(cfg.amp and device.type == "cuda")
        self.accum_steps = max(1, int(cfg.grad_accum_steps))
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        param_groups = model.get_parameter_groups(
            backbone_lr=cfg.backbone_lr,
            head_lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        self.optimizer = torch.optim.AdamW(param_groups)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def fit(self, loaders: dict):
        steps_per_epoch = max(1, math.ceil(len(loaders["train"]) / self.accum_steps))
        total_opt_steps = max(1, steps_per_epoch * self.cfg.epochs)
        warmup_steps = int(total_opt_steps * self.cfg.warmup_ratio)

        if self.cfg.lr_scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer, lr_lambda=_build_warmup_cosine_lambda(total_opt_steps, warmup_steps)
            )
            step_per_batch = True
        else:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode="min", factor=0.5, patience=2)
            step_per_batch = False

        best_score = float("inf")
        best_val_mae = float("inf")
        best_val_acc2 = 0.0
        best_epoch = 0
        best_state = None
        patience_counter = 0
        history = {"train_loss": [], "val_loss": [], "val_acc2": []}
        fit_start = time.perf_counter()

        sep = "=" * 114
        header = (
            f"{'Epoch':>5} | {'T-Loss':>7} | {'V-Loss':>7} | {'V-MAE':>7} | {'V-Corr':>7} | "
            f"{'V-Acc2':>7} | {'V-F1':>7} | {'BB-LR':>8} | {'Head-LR':>8} | {'Time':>7} | Note"
        )
        self.logger.info(sep)
        self.logger.info(header)
        self.logger.info(sep)

        os.makedirs(self.cfg.save_model_dir, exist_ok=True)
        ckpt_path = os.path.join(self.cfg.save_model_dir, f"{self.cfg.exp_name}_best.pt")
        total_batches = len(loaders["train"])
        log_interval = max(1, int(getattr(self.cfg, "log_interval", 50)))

        for epoch in range(1, self.cfg.epochs + 1):
            epoch_start = time.perf_counter()
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            train_loss_sum = 0.0
            n_batches = 0

            for step_idx, batch in enumerate(loaders["train"], start=1):
                batch = move_batch_to_device(batch, self.device)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    outputs = self.model(batch)
                    raw_loss, _ = self.criterion(outputs, batch["sentiment"], batch["emotion"], has_emotion=self.has_emotion)
                    scaled_loss = raw_loss / self.accum_steps

                self.scaler.scale(scaled_loss).backward()
                train_loss_sum += float(raw_loss.item())
                n_batches += 1

                if (step_idx % self.accum_steps == 0) or (step_idx == total_batches):
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)
                    if step_per_batch:
                        scheduler.step()

                if step_idx == 1 or step_idx % log_interval == 0 or step_idx == total_batches:
                    elapsed_so_far = max(1e-6, time.perf_counter() - epoch_start)
                    speed = step_idx / elapsed_so_far
                    eta_s = (total_batches - step_idx) / max(1e-6, speed)
                    self.logger.info(
                        f"[Epoch {epoch}/{self.cfg.epochs}] Step {step_idx}/{total_batches} | "
                        f"Loss: {train_loss_sum / n_batches:.4f} | {speed:.2f} batch/s | ETA: {eta_s:.0f}s"
                    )
                    for h in self.logger.handlers:
                        h.flush()

            train_loss = train_loss_sum / max(1, n_batches)
            val_metrics, _, _, _ = evaluate_loader(
                self.model, loaders["val"], self.criterion, self.device, has_emotion=self.has_emotion, use_amp=self.use_amp
            )
            if not step_per_batch:
                scheduler.step(val_metrics["mae"])

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_metrics["loss"])
            history["val_acc2"].append(val_metrics["acc2"])

            lrs = [float(g["lr"]) for g in self.optimizer.param_groups]
            bb_lr = min(lrs)
            hd_lr = max(lrs)
            elapsed = time.perf_counter() - epoch_start

            # Điểm chọn checkpoint cân bằng giữa giảm MAE và tăng Acc-2
            composite_score = val_metrics["mae"] - 0.20 * val_metrics["acc2"]
            is_best = composite_score < best_score
            note = "<-- BEST" if is_best else ""

            self.logger.info(
                f"{epoch:5d} | {train_loss:7.4f} | {val_metrics['loss']:7.4f} | "
                f"{val_metrics['mae']:7.4f} | {val_metrics['corr']:7.4f} | "
                f"{val_metrics['acc2']:7.4f} | {val_metrics['f1']:7.4f} | "
                f"{bb_lr:8.2e} | {hd_lr:8.2e} | {elapsed:6.1f}s | {note}"
            )
            for h in self.logger.handlers:
                h.flush()

            if is_best:
                best_score = composite_score
                best_val_mae = val_metrics["mae"]
                best_val_acc2 = val_metrics["acc2"]
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                torch.save({"state_dict": best_state, "config": self.cfg.to_dict()}, ckpt_path)
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.cfg.patience:
                    self.logger.info(sep)
                    self.logger.info(f"[Early Stopping] Stopped at epoch {epoch} (patience={self.cfg.patience}).")
                    break
        else:
            self.logger.info(sep)

        if best_state is not None:
            self.model.load_state_dict(best_state)
        if not os.path.exists(ckpt_path):
            torch.save({"state_dict": self.model.state_dict(), "config": self.cfg.to_dict()}, ckpt_path)

        total_time = time.perf_counter() - fit_start
        test_metrics, test_preds, test_targets, test_feats = evaluate_loader(
            self.model, loaders["test"], self.criterion, self.device, has_emotion=self.has_emotion, use_amp=self.use_amp
        )

        self.logger.info("")
        self.logger.info("=== TEST SUMMARY ===")
        self.logger.info(f"Best epoch     : {best_epoch} (Val MAE={best_val_mae:.4f}, Val Acc2={best_val_acc2*100:.2f}%)")
        self.logger.info(f"Checkpoint     : {ckpt_path}")
        self.logger.info(f"Total time     : {total_time:.1f}s")
        self.logger.info(
            f"Sentiment      : MAE={test_metrics['mae']:.4f} | Corr={test_metrics['corr']:.4f} | "
            f"Acc2={test_metrics['acc2']*100:.2f}% | F1={test_metrics['f1']*100:.2f}% | Acc7={test_metrics['acc7']*100:.2f}%"
        )
        if "emo_micro_f1" in test_metrics:
            self.logger.info(
                f"Emotion        : Micro-F1={test_metrics['emo_micro_f1']*100:.2f}% | "
                f"Macro-F1={test_metrics['emo_macro_f1']*100:.2f}% | "
                f"Weighted-F1={test_metrics['emo_weighted_f1']*100:.2f}%"
            )

        if self.cfg.plot:
            tag = self.cfg.exp_name
            plot_training_curves(history, os.path.join(self.cfg.viz_dir, f"curves_{tag}.png"))
            plot_confusion_matrix(test_preds, test_targets, os.path.join(self.cfg.viz_dir, f"cm_{tag}.png"))
            plot_tsne(test_feats, test_targets, f"t-SNE ({tag})", os.path.join(self.cfg.viz_dir, f"tsne_{tag}.png"))
            self.logger.info(f"Plots saved    : {self.cfg.viz_dir}")

        return test_metrics, ckpt_path
