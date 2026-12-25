import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from datasets.media_io import TextTokenizerWrapper
from datasets.raw_video_dataset import RawMultimodalDataset, make_raw_collate_fn, parse_raw_metadata


def _dataloader_worker_init_fn(worker_id: int):
    """Chặn deadlock OpenCV đa luồng khi DataLoader fork() trên Linux / Google Colab."""
    try:
        import cv2
        cv2.setNumThreads(0)
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass


class SyntheticRawDataset(Dataset):
    """Sinh dữ liệu thô giả lập (câu tiếng Anh + sóng âm 16kHz + khung hình RGB) để kiểm thử nhanh pipeline."""

    POS_TEXTS = [
        "This movie was genuinely inspiring, heartfelt, and brilliantly acted from start to finish!",
        "I absolutely loved the speaker's enthusiasm and clear explanation of every topic.",
        "Such a wonderful product, great build quality and exceeded all my expectations.",
    ]
    NEG_TEXTS = [
        "Honestly a terrible experience, boring storyline and completely wasted two hours of my life.",
        "Very disappointing quality, frustrating audio issues and poor presentation overall.",
        "I hated how confusing and slow everything felt throughout the entire clip.",
    ]

    def __init__(self, n_samples: int = 32, sample_rate: int = 16000, max_sec: float = 2.0, num_frames: int = 8, image_size: int = 64, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.records = []
        max_samples = int(sample_rate * max_sec)
        t = np.linspace(0, max_sec, max_samples, dtype=np.float32)

        for i in range(n_samples):
            is_pos = (i % 2 == 0)
            score = float(rng.uniform(0.6, 2.8) if is_pos else rng.uniform(-2.8, -0.6))
            txt = self.POS_TEXTS[i % len(self.POS_TEXTS)] if is_pos else self.NEG_TEXTS[i % len(self.NEG_TEXTS)]
            freq = 440.0 if is_pos else 180.0
            wave = (0.5 * np.sin(2 * np.pi * freq * t) + 0.1 * rng.standard_normal(max_samples)).astype(np.float32)
            frames = rng.normal(loc=0.3 if is_pos else -0.3, scale=0.5, size=(num_frames, 3, image_size, image_size)).astype(np.float32)
            emo = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0] if is_pos else [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]

            self.records.append({
                "uid": f"syn_{i:04d}",
                "raw_text": txt,
                "audio_waveform": torch.from_numpy(wave),
                "audio_valid_samples": max_samples,
                "video_frames": torch.from_numpy(frames),
                "video_valid_frames": num_frames,
                "sentiment": torch.tensor(score, dtype=torch.float32),
                "emotion": torch.tensor(emo, dtype=torch.float32),
                "has_emotion": True,
            })

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        return self.records[idx]


def build_raw_dataloaders(cfg):
    """Khởi tạo Tokenizer và DataLoader cho train / val / test từ dữ liệu thô hoặc synthetic."""
    tokenizer = TextTokenizerWrapper(backbone_name=cfg.text_backbone, max_len=cfg.max_text_len)
    collate_fn = make_raw_collate_fn(tokenizer)

    if cfg.synthetic:
        img_sz = min(cfg.image_size, 64) if cfg.visual_backbone == "tiny-local" else cfg.image_size
        train_ds = SyntheticRawDataset(48, cfg.audio_sample_rate, min(cfg.max_audio_sec, 2.0), cfg.num_video_frames, img_sz, seed=cfg.seed)
        val_ds = SyntheticRawDataset(16, cfg.audio_sample_rate, min(cfg.max_audio_sec, 2.0), cfg.num_video_frames, img_sz, seed=cfg.seed + 1)
        test_ds = SyntheticRawDataset(16, cfg.audio_sample_rate, min(cfg.max_audio_sec, 2.0), cfg.num_video_frames, img_sz, seed=cfg.seed + 2)
        has_emotion = True
    else:
        splits = parse_raw_metadata(cfg.raw_data_root, cfg.metadata_csv)
        if not splits["train"]:
            raise ValueError(f"Không có mẫu train nào trong '{cfg.raw_data_root}'.")
        dry_run_n = int(getattr(cfg, "dry_run_samples", 0) or 0)
        if dry_run_n > 0:
            splits["train"] = splits["train"][:dry_run_n]
            val_n = max(4, dry_run_n // 2)
            if splits["val"]:
                splits["val"] = splits["val"][:val_n]
            if splits["test"]:
                splits["test"] = splits["test"][:val_n]
        common_kw = dict(
            audio_sample_rate=cfg.audio_sample_rate,
            max_audio_sec=cfg.max_audio_sec,
            num_video_frames=cfg.num_video_frames,
            image_size=cfg.image_size,
            detect_face=cfg.detect_face,
            audio_cache_dir=cfg.audio_cache_dir,
            frames_cache_dir=getattr(cfg, "frames_cache_dir", ""),
            mode=cfg.mode,
        )
        train_ds = RawMultimodalDataset(splits["train"], **common_kw)
        val_ds = RawMultimodalDataset(splits["val"] or splits["test"], **common_kw)
        test_ds = RawMultimodalDataset(splits["test"] or splits["val"], **common_kw)
        has_emotion = train_ds.has_emotion

    pin = torch.cuda.is_available()
    nw = 0 if cfg.synthetic else min(max(0, int(cfg.num_workers)), os.cpu_count() or 2)
    dl_kw = dict(
        batch_size=cfg.batch_size,
        collate_fn=collate_fn,
        num_workers=nw,
        pin_memory=pin,
    )
    if nw > 0:
        dl_kw["worker_init_fn"] = _dataloader_worker_init_fn
        dl_kw["persistent_workers"] = True
        dl_kw["prefetch_factor"] = 2

    loaders = {
        "train": DataLoader(train_ds, shuffle=True, **dl_kw),
        "val": DataLoader(val_ds, shuffle=False, **dl_kw),
        "test": DataLoader(test_ds, shuffle=False, **dl_kw),
    }
    meta = {"has_emotion": has_emotion, "num_emotions": 6, "tokenizer": tokenizer}
    return loaders, meta
