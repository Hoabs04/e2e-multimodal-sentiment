import argparse
from configs.config import ExperimentConfig
from evaluation.evaluate import run_single_experiment, save_ablation_summary


def main():
    parser = argparse.ArgumentParser(description="Chạy 5 cấu hình Ablation Study trên dữ liệu thô (Colab Pro)")
    parser.add_argument("--raw-data-root", type=str, default="data/CMU_MOSI_Raw")
    parser.add_argument("--audio-cache-dir", type=str, default="")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--offline-tiny", action="store_true")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()

    t_bb = "tiny-local" if args.offline_tiny else "roberta-base"
    a_bb = "tiny-local" if args.offline_tiny else "facebook/wav2vec2-base"
    v_bb = "tiny-local" if args.offline_tiny else "resnet18"

    configs = [
        ("Chỉ dùng Văn bản thô (RoBERTa)", "ablation_raw_text", "text_only", 0.0, False),
        ("Chỉ dùng Âm thanh thô (Wav2Vec2)", "ablation_raw_audio", "audio_only", 0.0, False),
        ("Chỉ dùng Video khuôn mặt thô (ResNet18)", "ablation_raw_visual", "visual_only", 0.0, False),
        ("End-to-End Cross-Modal (Baseline)", "baseline_raw_e2e", "multimodal", 0.0, True),
        ("End-to-End Cross-Modal + InfoNCE & SupCon", "proposed_raw_e2e", "multimodal", 0.15, True),
    ]

    summary = []
    for label, exp_name, mode, lam, do_plot in configs:
        print(f"\n================ {label} ================")
        cfg = ExperimentConfig(
            exp_name=exp_name,
            raw_data_root=args.raw_data_root,
            audio_cache_dir=args.audio_cache_dir,
            synthetic=args.synthetic,
            mode=mode,
            text_backbone=t_bb,
            audio_backbone=a_bb,
            visual_backbone=v_bb,
            lambda_cl=lam,
            beta_supcon=1.0 if lam > 0 else 0.0,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            seed=args.seed,
            plot=do_plot,
        )
        metrics, _ = run_single_experiment(cfg)
        summary.append((label, metrics))

    table_str, txt_path, csv_path = save_ablation_summary(summary, "visualization/results")
    print("\n=== TỔNG HỢP BẢNG ABLATION STUDY (END-TO-END RAW) ===")
    print(table_str)
    print(f"[Info] Đã lưu bảng tại: {txt_path} và {csv_path}")


if __name__ == "__main__":
    main()
