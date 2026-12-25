"""
Công cụ chuẩn bị dữ liệu thô CMU-MOSI / CMU-MOSEI Raw trên Google Colab Pro:
1. Tải từ Kaggle (`--kaggle-dataset`) hoặc giải nén từ Google Drive (`--archive-path`).
2. Tiền trích xuất sóng âm 16kHz mono `.wav` từ toàn bộ file `.mp4` ra SSD Colab (`--extract-wav`)
   giúp tăng tốc huấn luyện End-to-End gấp 3-4 lần mà vẫn giữ nguyên sóng âm thô cho Wav2Vec2!
3. Sinh bộ file `.wav` + `.avi`/`.mp4` + `label.csv` mẫu thật trên ổ đĩa (`--generate-demo-raw`) để test luồng đọc file.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
import shutil
import subprocess
import sys
import wave
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from datasets.media_io import extract_and_cache_video_frames
from datasets.raw_video_dataset import parse_raw_metadata

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def _iter_progress(iterator, total: int, desc: str):
    if tqdm is not None:
        yield from tqdm(iterator, total=total, desc=desc)
    else:
        for idx, item in enumerate(iterator, start=1):
            if idx == 1 or idx % 500 == 0 or idx == total:
                print(f"[{desc}] {idx}/{total}", flush=True)
            yield item


def extract_wav_cache(raw_data_root: str, wav_cache_dir: str, sample_rate: int = 16000, workers: int = None):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Cần có ffmpeg (trên Google Colab đã cài sẵn) để trích xuất nhanh .wav từ .mp4.")

    splits = parse_raw_metadata(raw_data_root)
    all_records = splits["train"] + splits["val"] + splits["test"]
    os.makedirs(wav_cache_dir, exist_ok=True)
    if not workers or workers <= 0:
        workers = min(8, os.cpu_count() or 4)

    def _convert_one(rec):
        dst = os.path.join(wav_cache_dir, f"{rec['uid']}.wav")
        if os.path.exists(dst):
            return True
        src = rec["video_path"]
        if not os.path.exists(src):
            return False
        cmd = [
            "ffmpeg", "-y", "-i", src,
            "-vn", "-ac", "1", "-ar", str(sample_rate),
            "-acodec", "pcm_s16le", "-loglevel", "error", dst,
        ]
        res = subprocess.run(cmd, check=False)
        return res.returncode == 0

    ok_count = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for ok in _iter_progress(ex.map(_convert_one, all_records), total=len(all_records), desc="Extract WAV 16kHz"):
            if ok:
                ok_count += 1
    print(f"[Done] Đã trích xuất {ok_count}/{len(all_records)} file .wav 16kHz vào: {wav_cache_dir}")
    if all_records and ok_count == 0:
        sample_path = all_records[0].get("video_path", "")
        raise RuntimeError(f"Không trích xuất được file .wav nào! Hãy kiểm tra đường dẫn video (ví dụ: {sample_path}).")


def extract_frames_cache(
    raw_data_root: str,
    frames_cache_dir: str,
    num_frames: int = 12,
    image_size: int = 224,
    detect_face: bool = True,
    workers: int = None,
):
    """Tiền trích xuất sẵn khung hình khuôn mặt JPEG (.npz) lên SSD Colab để tăng tốc đọc video 5-10x."""
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass

    splits = parse_raw_metadata(raw_data_root)
    all_records = splits["train"] + splits["val"] + splits["test"]
    os.makedirs(frames_cache_dir, exist_ok=True)
    if not workers or workers <= 0:
        workers = min(8, os.cpu_count() or 4)

    def _extract_one(rec):
        dst = os.path.join(frames_cache_dir, f"{rec['uid']}.npz")
        if os.path.exists(dst):
            return True
        src = rec["video_path"]
        if not os.path.exists(src):
            return False
        return extract_and_cache_video_frames(
            src,
            dst,
            num_frames=num_frames,
            image_size=image_size,
            detect_face=detect_face,
        )

    ok_count = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for ok in _iter_progress(ex.map(_extract_one, all_records), total=len(all_records), desc="Extract Face Frames"):
            if ok:
                ok_count += 1
    print(f"[Done] Đã trích xuất {ok_count}/{len(all_records)} file khung hình (.npz) vào: {frames_cache_dir}")
    if all_records and ok_count == 0:
        sample_path = all_records[0].get("video_path", "")
        raise RuntimeError(f"Không trích xuất được file khung hình nào! Hãy kiểm tra đường dẫn video (ví dụ: {sample_path}).")


def generate_demo_raw_folder(target_root: str, n_per_split: int = 8, sample_rate: int = 16000):
    """Tạo thư mục chuẩn MMSA Raw (`label.csv` + `Raw/<video_id>/<clip_id>.mp4`/`.wav`) để kiểm thử đọc đĩa thật."""
    os.makedirs(target_root, exist_ok=True)
    csv_path = os.path.join(target_root, "label.csv")
    rng = np.random.default_rng(42)

    try:
        import cv2
        has_cv2 = True
    except ImportError:
        has_cv2 = False

    rows = []
    for split_mode in ("train", "valid", "test"):
        for i in range(n_per_split):
            vid = f"vid_{split_mode}"
            cid = f"{i:03d}"
            clip_dir = os.path.join(target_root, "Raw", vid)
            os.makedirs(clip_dir, exist_ok=True)

            is_pos = (i % 2 == 0)
            score = round(float(rng.uniform(0.5, 2.5) if is_pos else rng.uniform(-2.5, -0.5)), 3)
            text = (
                "Really great presentation and super clear examples!"
                if is_pos
                else "Terrible pacing and very disappointing explanation."
            )

            wav_path = os.path.join(clip_dir, f"{cid}.wav")
            t = np.linspace(0, 1.5, int(sample_rate * 1.5), dtype=np.float32)
            pcm = (np.sin(2 * np.pi * (440 if is_pos else 200) * t) * 12000).astype(np.int16)
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm.tobytes())

            video_rel = os.path.join("Raw", vid, f"{cid}.wav")
            if has_cv2:
                avi_path = os.path.join(clip_dir, f"{cid}.avi")
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                writer = cv2.VideoWriter(avi_path, fourcc, 8.0, (96, 96))
                for _ in range(12):
                    frame = rng.integers(40 if not is_pos else 120, 220, size=(96, 96, 3), dtype=np.uint8)
                    writer.write(frame)
                writer.release()
                video_rel = os.path.join("Raw", vid, f"{cid}.avi")

            rows.append({
                "video_id": vid,
                "clip_id": cid,
                "video_path": video_rel,
                "audio_path": wav_path,
                "text": text,
                "label": score,
                "annotation": "Positive" if score > 0 else "Negative",
                "mode": split_mode,
            })

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["video_id", "clip_id", "video_path", "audio_path", "text", "label", "annotation", "mode"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[Done] Đã tạo bộ dữ liệu thô kiểm thử tại: {target_root} ({len(rows)} clips)")


def main():
    parser = argparse.ArgumentParser(description="Tải & Chuẩn bị dữ liệu thô CMU-MOSI / CMU-MOSEI Raw cho Colab Pro")
    parser.add_argument("--raw-root", type=str, default="data/CMU_MOSI_Raw")
    parser.add_argument("--kaggle-dataset", type=str, default="", help="Ví dụ: <owner>/<cmu-mosi-raw-dataset>")
    parser.add_argument("--archive-path", type=str, default="", help="Giải nén file .zip/.tar.gz từ Google Drive ra --raw-root")
    parser.add_argument("--extract-wav", action="store_true", help="Trích xuất sẵn .wav 16kHz ra --wav-cache")
    parser.add_argument("--wav-cache", type=str, default="data/wav_cache_16k")
    parser.add_argument("--extract-frames", action="store_true", help="Trích xuất sẵn khung hình khuôn mặt (.npz) ra --frames-cache")
    parser.add_argument("--frames-cache", type=str, default="data/frames_cache")
    parser.add_argument("--num-frames", type=int, default=12)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--no-detect-face", action="store_true")
    parser.add_argument("--workers", type=int, default=0, help="Số luồng xử lý (0 = tự động)")
    parser.add_argument("--generate-demo-raw", action="store_true", help="Tạo thư mục dữ liệu thô mẫu để test")
    args = parser.parse_args()

    if args.generate_demo_raw:
        generate_demo_raw_folder(args.raw_root)
        return

    if args.kaggle_dataset:
        os.makedirs(args.raw_root, exist_ok=True)
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", args.kaggle_dataset, "-p", args.raw_root, "--unzip"],
            check=True,
        )
        print(f"[Done] Đã tải và giải nén Kaggle dataset '{args.kaggle_dataset}' vào {args.raw_root}")

    if args.archive_path:
        os.makedirs(args.raw_root, exist_ok=True)
        shutil.unpack_archive(args.archive_path, args.raw_root)
        print(f"[Done] Đã giải nén '{args.archive_path}' vào {args.raw_root}")

    if args.extract_wav:
        extract_wav_cache(args.raw_root, args.wav_cache, workers=args.workers)

    if args.extract_frames:
        extract_frames_cache(
            args.raw_root,
            args.frames_cache,
            num_frames=args.num_frames,
            image_size=args.image_size,
            detect_face=not args.no_detect_face,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
