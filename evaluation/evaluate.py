from dataclasses import replace
from datetime import datetime
import csv
import os
import numpy as np
import torch

from configs.config import ExperimentConfig
from datasets.data_module import build_raw_dataloaders
from models.raw_multimodal_net import EndToEndRawMultimodalModel
from models.losses import HybridMultimodalLoss
from training.trainer import EndToEndMultimodalTrainer, evaluate_loader
from utils.logger import resolve_run_name, setup_logger, close_logger
from utils.seed import set_seed


def build_model_from_cfg(cfg: ExperimentConfig, num_emotions: int = 6, pretrained: bool = True) -> EndToEndRawMultimodalModel:
    return EndToEndRawMultimodalModel(
        text_backbone=cfg.text_backbone,
        audio_backbone=cfg.audio_backbone,
        visual_backbone=cfg.visual_backbone,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        num_emotions=num_emotions,
        proj_dim=cfg.proj_dim,
        dropout=cfg.dropout,
        input_dropout=cfg.input_dropout,
        modality_dropout=cfg.modality_dropout,
        freeze_text_layers=cfg.freeze_text_layers,
        freeze_audio_layers=cfg.freeze_audio_layers,
        freeze_visual_stages=cfg.freeze_visual_stages,
        deep_infonce=cfg.deep_infonce,
        mode=cfg.mode,
        pretrained=pretrained,
    )


def build_criterion_from_cfg(cfg: ExperimentConfig) -> HybridMultimodalLoss:
    return HybridMultimodalLoss(
        aux_cls_weight=cfg.aux_cls_weight,
        alpha_emo=cfg.alpha_emo,
        lambda_cl=cfg.lambda_cl,
        beta_supcon=cfg.beta_supcon,
        temperature=cfg.temperature,
        supcon_margin=cfg.supcon_margin,
    )


def run_single_experiment(cfg: ExperimentConfig):
    """Huấn luyện & đánh giá End-to-End từ dữ liệu thô, tự đánh số phiên bản _v1, _v2..."""
    run_name = (
        resolve_run_name(cfg.exp_name, cfg.save_model_dir, cfg.log_dir)
        if cfg.auto_version
        else cfg.exp_name
    )
    log_filename = cfg.log_file if (cfg.log_file and not cfg.auto_version) else f"{run_name}.log"
    log_path = os.path.join(cfg.log_dir, log_filename) if cfg.log_dir else log_filename
    run_cfg = replace(cfg, exp_name=run_name, log_file=log_path)

    set_seed(run_cfg.seed)
    logger = setup_logger(run_name, log_file=log_path)
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        loaders, meta = build_raw_dataloaders(run_cfg)

        n_train = len(loaders["train"].dataset)
        n_val = len(loaders["val"].dataset)
        n_test = len(loaders["test"].dataset)
        run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        logger.info(f"=== END-TO-END RAW TRAIN RUN ({run_ts}) ===")
        logger.info(f"Experiment     : {run_name}")
        logger.info(f"Mode           : {run_cfg.mode}")
        logger.info(f"Device         : {gpu_name}")
        logger.info(f"Raw Dataset    : {'synthetic_raw' if run_cfg.synthetic else run_cfg.raw_data_root}")
        logger.info(f"Samples        : train={n_train}, val={n_val}, test={n_test}")
        logger.info(f"Backbones      : text={run_cfg.text_backbone} | audio={run_cfg.audio_backbone} | visual={run_cfg.visual_backbone}")
        logger.info(f"Fusion dims    : d_model={run_cfg.d_model}, heads={run_cfg.num_heads}, layers={run_cfg.num_layers}, dropout={run_cfg.dropout}")
        logger.info(f"Loss weights   : aux_cls={run_cfg.aux_cls_weight}, lambda_cl={run_cfg.lambda_cl}, beta_supcon={run_cfg.beta_supcon}, temp={run_cfg.temperature}")
        logger.info(f"Batch / Accum  : {run_cfg.batch_size} x {run_cfg.grad_accum_steps} (eff={run_cfg.batch_size * run_cfg.grad_accum_steps})")
        logger.info(f"LRs            : backbone_lr={run_cfg.backbone_lr} | head_lr={run_cfg.lr} (wd={run_cfg.weight_decay})")
        logger.info(f"Epochs         : {run_cfg.epochs} (patience={run_cfg.patience}, scheduler={run_cfg.lr_scheduler})")
        logger.info(f"Seed / AMP     : {run_cfg.seed} / {run_cfg.amp}")
        logger.info("")

        model = build_model_from_cfg(run_cfg, num_emotions=meta.get("num_emotions", 6)).to(device)
        criterion = build_criterion_from_cfg(run_cfg)
        trainer = EndToEndMultimodalTrainer(
            model, criterion, run_cfg, device, logger, has_emotion=meta.get("has_emotion", False)
        )
        return trainer.fit(loaders)
    finally:
        close_logger(logger)


def evaluate_checkpoint(ckpt_path: str, raw_data_root: str = None, synthetic: bool = False, batch_size: int = 8):
    """Tải checkpoint End-to-End đã lưu và chấm điểm trên tập Test dữ liệu thô."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_cfg = ExperimentConfig(**ckpt["config"])
    if raw_data_root:
        saved_cfg.raw_data_root = raw_data_root
    saved_cfg.synthetic = synthetic
    saved_cfg.batch_size = batch_size

    loaders, meta = build_raw_dataloaders(saved_cfg)
    model = build_model_from_cfg(saved_cfg, num_emotions=meta.get("num_emotions", 6)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    criterion = build_criterion_from_cfg(saved_cfg)
    metrics, _, _, _ = evaluate_loader(
        model, loaders["test"], criterion, device, has_emotion=meta.get("has_emotion", False)
    )
    return metrics


def save_ablation_summary(summary: list, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    txt_path = os.path.join(out_dir, "ablation_raw_table.txt")
    csv_path = os.path.join(out_dir, "ablation_raw_table.csv")

    header = f"{'Cấu hình mô hình (End-to-End Raw)':<44} | {'MAE':>7} | {'Corr':>7} | {'Acc2%':>7} | {'F1%':>7} | {'Acc7%':>7}"
    lines = [header, "-" * len(header)]
    csv_rows = []
    for label, m in summary:
        lines.append(
            f"{label:<44} | {m['mae']:>7.4f} | {m['corr']:>7.4f} | "
            f"{m['acc2']*100:>7.2f} | {m['f1']*100:>7.2f} | {m.get('acc7', 0.0)*100:>7.2f}"
        )
        csv_rows.append({
            "config": label,
            "mae": round(m["mae"], 4),
            "corr": round(m["corr"], 4),
            "acc2": round(m["acc2"] * 100, 2),
            "f1": round(m["f1"] * 100, 2),
            "acc7": round(m.get("acc7", 0.0) * 100, 2),
        })

    table_str = "\n".join(lines)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(table_str + "\n")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config", "mae", "corr", "acc2", "f1", "acc7"])
        writer.writeheader()
        writer.writerows(csv_rows)
    return table_str, txt_path, csv_path
