import argparse
from evaluation.evaluate import evaluate_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Đánh giá nhanh trọng số End-to-End tốt nhất trong saved_model/")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--raw-data-root", type=str, default="data/CMU_MOSI_Raw")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    metrics = evaluate_checkpoint(
        args.ckpt, raw_data_root=args.raw_data_root, synthetic=args.synthetic, batch_size=args.batch_size
    )
    print(f"=== ĐÁNH GIÁ CHECKPOINT END-TO-END: {args.ckpt} ===")
    for k, v in metrics.items():
        print(f"  {k:<18}: {v:.4f}")


if __name__ == "__main__":
    main()
