import argparse
from configs.config import load_config
from evaluation.evaluate import run_single_experiment


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện End-to-End từ dữ liệu thô (Video .mp4 + Audio .wav + Text)")
    parser.add_argument("--config", type=str, default="experiments/proposed_raw_e2e.yaml")
    parser.add_argument("--exp-name", type=str, default=None, help="Ghi đè tên thí nghiệm")
    parser.add_argument("--raw-data-root", type=str, default=None, help="Đường dẫn thư mục dữ liệu thô (label.csv + Raw/)")
    parser.add_argument("--audio-cache-dir", type=str, default=None, help="Thư mục chứa sẵn .wav 16kHz trên SSD Colab")
    parser.add_argument("--frames-cache-dir", type=str, default=None, help="Thư mục chứa sẵn khung hình JPEG (.npz) trên SSD Colab")
    parser.add_argument("--synthetic", action="store_true", help="Chạy kiểm thử nhanh bằng dữ liệu thô giả lập")
    parser.add_argument("--offline-tiny", action="store_true", help="Dùng 3 backbone tiny-local không cần tải HuggingFace")
    parser.add_argument("--dry-run", action="store_true", help="Chạy kiểm thử nhanh pipeline trên một tập nhỏ dữ liệu thật")
    parser.add_argument("--dry-run-samples", type=int, default=32, help="Số mẫu train khi chạy --dry-run")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--lambda-cl", type=float, default=None)
    parser.add_argument("--beta-supcon", type=float, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--no-detect-face", action="store_true", help="Tắt HaarCascade cắt mặt (dùng center crop cho nhanh)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save-model-dir", type=str, default=None)
    parser.add_argument("--viz-dir", type=str, default=None)
    parser.add_argument("--log-dir", type=str, default=None)
    parser.add_argument("--no-auto-version", action="store_true", help="Giữ nguyên exp_name, không tự nối _v1/_v2")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    overrides = {
        "exp_name": args.exp_name,
        "raw_data_root": args.raw_data_root,
        "audio_cache_dir": args.audio_cache_dir,
        "frames_cache_dir": args.frames_cache_dir,
        "synthetic": True if args.synthetic else None,
        "dry_run_samples": args.dry_run_samples if args.dry_run else None,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "lr": args.lr,
        "backbone_lr": args.backbone_lr,
        "dropout": args.dropout,
        "lambda_cl": args.lambda_cl,
        "beta_supcon": args.beta_supcon,
        "patience": args.patience,
        "num_workers": args.num_workers,
        "log_interval": args.log_interval,
        "detect_face": False if args.no_detect_face else None,
        "seed": args.seed,
        "save_model_dir": args.save_model_dir,
        "viz_dir": args.viz_dir,
        "log_dir": args.log_dir,
        "auto_version": False if args.no_auto_version else None,
    }
    if args.offline_tiny:
        overrides.update({
            "text_backbone": "tiny-local",
            "audio_backbone": "tiny-local",
            "visual_backbone": "tiny-local",
        })
    cfg = load_config(args.config, overrides=overrides)
    run_single_experiment(cfg)
