import csv
import os
import numpy as np
import torch
from torch.utils.data import Dataset

from datasets.media_io import extract_video_frames, load_audio_waveform, TextTokenizerWrapper

EMOTION_COLS = ["happy", "sad", "angry", "fear", "disgust", "surprise"]


def parse_raw_metadata(raw_data_root: str, metadata_csv: str = "") -> dict[str, list[dict]]:
    """
    Đọc danh sách mẫu dữ liệu thô từ chuẩn MMSA (`label.csv` + `Raw/<video_id>/<clip_id>.mp4`)
    hoặc chuẩn tùy chỉnh (`metadata.csv` có cột `video_path, text, sentiment, split`).
    Trả về dict: {"train": [...], "val": [...], "test": [...]}.
    """
    csv_path = metadata_csv if metadata_csv else os.path.join(raw_data_root, "label.csv")
    if not os.path.exists(csv_path):
        alt_csv = os.path.join(raw_data_root, "metadata.csv")
        if os.path.exists(alt_csv):
            csv_path = alt_csv
        else:
            raise FileNotFoundError(
                f"Không tìm thấy file nhãn dữ liệu thô tại '{csv_path}'. "
                f"Hãy kiểm tra đường dẫn raw_data_root hoặc chạy scripts/prepare_raw_data.py."
            )

    splits = {"train": [], "val": [], "test": []}
    split_map = {
        "train": "train",
        "valid": "val",
        "val": "val",
        "dev": "val",
        "test": "test",
    }

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = [c.strip().lower() for c in (reader.fieldnames or [])]
        has_emo_cols = all(ec in fieldnames for ec in EMOTION_COLS)

        for row in reader:
            norm_row = {k.strip().lower(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}

            raw_mode = norm_row.get("mode", norm_row.get("split", "train")).lower()
            split_key = split_map.get(raw_mode)
            if split_key is None:
                continue

            # Xác định đường dẫn video .mp4 / audio .wav
            if "video_path" in norm_row and norm_row["video_path"]:
                rel_p = norm_row["video_path"]
                video_path = rel_p if os.path.isabs(rel_p) else os.path.join(raw_data_root, rel_p)
                clip_uid = os.path.splitext(os.path.basename(rel_p))[0]
            else:
                vid = norm_row.get("video_id", "")
                cid = norm_row.get("clip_id", "")
                clip_uid = f"{vid}_{cid}"
                candidates = [
                    os.path.join(raw_data_root, "Raw", vid, f"{cid}.mp4"),
                    os.path.join(raw_data_root, "Raw", "Videos", vid, f"{cid}.mp4"),
                    os.path.join(raw_data_root, vid, f"{cid}.mp4"),
                ]
                video_path = next((p for p in candidates if os.path.exists(p)), candidates[0])

            text = norm_row.get("text", norm_row.get("transcript", ""))
            sent_str = norm_row.get("label", norm_row.get("sentiment", "0.0"))
            sentiment = float(sent_str) if sent_str != "" else 0.0

            if has_emo_cols:
                emo = [1.0 if float(norm_row.get(ec, 0.0)) > 0 else 0.0 for ec in EMOTION_COLS]
                has_emotion = True
            else:
                emo = [0.0] * 6
                has_emotion = False

            splits[split_key].append({
                "uid": clip_uid,
                "video_path": video_path,
                "audio_path": norm_row.get("audio_path", ""),
                "text": text,
                "sentiment": sentiment,
                "emotion": emo,
                "has_emotion": has_emotion,
            })

    return splits


class RawMultimodalDataset(Dataset):
    """Dataset nạp trực tiếp Video thô (.mp4) + Sóng âm thô 16kHz (.wav/.mp4) + Câu lời thoại thô."""

    def __init__(
        self,
        records: list[dict],
        audio_sample_rate: int = 16000,
        max_audio_sec: float = 6.0,
        num_video_frames: int = 12,
        image_size: int = 224,
        detect_face: bool = True,
        audio_cache_dir: str = "",
        frames_cache_dir: str = "",
        mode: str = "multimodal",
    ):
        self.records = records
        self.audio_sample_rate = audio_sample_rate
        self.max_audio_sec = max_audio_sec
        self.num_video_frames = num_video_frames
        self.image_size = image_size
        self.detect_face = detect_face
        self.audio_cache_dir = audio_cache_dir
        self.frames_cache_dir = frames_cache_dir
        self.mode = mode
        self.has_emotion = bool(records and records[0].get("has_emotion", False))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        vpath = rec["video_path"]
        apath = rec.get("audio_path") or vpath

        cached_wav = (
            os.path.join(self.audio_cache_dir, f"{rec['uid']}.wav")
            if self.audio_cache_dir
            else None
        )
        cached_frames = (
            os.path.join(self.frames_cache_dir, f"{rec['uid']}.npz")
            if self.frames_cache_dir
            else None
        )

        if self.mode in ("multimodal", "audio_only"):
            waveform, valid_audio = load_audio_waveform(
                apath,
                sample_rate=self.audio_sample_rate,
                max_sec=self.max_audio_sec,
                cached_wav_path=cached_wav,
            )
        else:
            waveform = np.zeros((1600,), dtype=np.float32)
            valid_audio = 0

        if self.mode in ("multimodal", "visual_only"):
            frames, valid_frames = extract_video_frames(
                vpath,
                num_frames=self.num_video_frames,
                image_size=self.image_size,
                detect_face=self.detect_face,
                cached_frames_path=cached_frames,
            )
        else:
            frames = np.zeros((1, 3, 1, 1), dtype=np.float32)
            valid_frames = 0

        return {
            "uid": rec["uid"],
            "raw_text": rec["text"],
            "audio_waveform": torch.from_numpy(waveform),
            "audio_valid_samples": valid_audio,
            "video_frames": torch.from_numpy(frames),
            "video_valid_frames": valid_frames,
            "sentiment": torch.tensor(rec["sentiment"], dtype=torch.float32),
            "emotion": torch.tensor(rec["emotion"], dtype=torch.float32),
            "has_emotion": rec["has_emotion"],
        }


def make_raw_collate_fn(tokenizer: TextTokenizerWrapper):
    """Gom batch dữ liệu thô: Tokenize văn bản theo độ dài động của batch + cắt sóng âm theo max_len thực tế."""

    def collate_fn(batch: list[dict]) -> dict:
        texts = [item["raw_text"] for item in batch]
        tok = tokenizer.encode_batch(texts)

        # Cắt sóng âm theo mẫu dài nhất thực tế trong batch (tối thiểu 1600 mẫu = 0.1s cho Wav2Vec2 CNN)
        valid_audios = [int(item["audio_valid_samples"]) for item in batch]
        max_a = max(max(valid_audios, default=0), 1600)
        waveforms = torch.stack([item["audio_waveform"][:max_a] for item in batch], dim=0)

        audio_attn_mask = torch.zeros((len(batch), max_a), dtype=torch.long)
        for i, va in enumerate(valid_audios):
            if va > 0:
                audio_attn_mask[i, : min(va, max_a)] = 1

        frames = torch.stack([item["video_frames"] for item in batch], dim=0)  # (B, F, 3, H, W)
        num_f = frames.size(1)
        video_pad_mask = torch.zeros((len(batch), num_f), dtype=torch.bool)
        for i, item in enumerate(batch):
            vf = int(item["video_valid_frames"])
            if vf == 0:
                video_pad_mask[i, :] = True
                video_pad_mask[i, 0] = False  # giữ ít nhất 1 token để tránh NaN trong MultiheadAttention

        return {
            "uids": [item["uid"] for item in batch],
            "raw_texts": texts,
            "text_input_ids": tok["input_ids"],
            "text_attention_mask": tok["attention_mask"],
            "audio_waveforms": waveforms,
            "audio_attention_mask": audio_attn_mask,
            "audio_has_signal": torch.tensor([va > 0 for va in valid_audios], dtype=torch.bool),
            "video_frames": frames,
            "video_pad_mask": video_pad_mask,
            "video_has_signal": torch.tensor([int(item["video_valid_frames"]) > 0 for item in batch], dtype=torch.bool),
            "sentiment": torch.stack([item["sentiment"] for item in batch], dim=0),
            "emotion": torch.stack([item["emotion"] for item in batch], dim=0),
            "has_emotion": any(item["has_emotion"] for item in batch),
        }

    return collate_fn
