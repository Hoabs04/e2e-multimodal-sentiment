from dataclasses import dataclass, asdict
import yaml


@dataclass
class ExperimentConfig:
    exp_name: str = "proposed_raw_e2e"
    # Thư mục gốc chứa label.csv + Raw/<video_id>/<clip_id>.mp4 (chuẩn MMSA CMU-MOSI / CMU-MOSEI Raw)
    raw_data_root: str = "data/CMU_MOSI_Raw"
    metadata_csv: str = ""  # Tùy chọn đường dẫn file CSV nếu khác <raw_data_root>/label.csv
    audio_cache_dir: str = ""  # Thư mục lưu sẵn .wav 16kHz trên SSD Colab để tăng tốc đọc audio
    frames_cache_dir: str = ""  # Thư mục lưu sẵn khung hình khuôn mặt JPEG (.npz) trên SSD Colab
    synthetic: bool = False
    mode: str = "multimodal"  # multimodal | text_only | audio_only | visual_only

    # 3 Backbone huấn luyện End-to-End trực tiếp từ dữ liệu thô
    text_backbone: str = "roberta-base"            # roberta-base | bert-base-uncased | tiny-local
    audio_backbone: str = "facebook/wav2vec2-base" # facebook/wav2vec2-base | mel-cnn | tiny-local
    visual_backbone: str = "resnet18"              # resnet18 | mobilenet_v3_small | tiny-local

    # Tham số cắt mẫu dữ liệu thô
    max_text_len: int = 96
    audio_sample_rate: int = 16000
    max_audio_sec: float = 6.0      # 6 giây * 16000 = 96.000 mẫu sóng âm (~300 frame Wav2Vec2)
    num_video_frames: int = 12      # Lấy đều 12 khung hình khuôn mặt từ clip .mp4
    image_size: int = 224
    detect_face: bool = True        # Cắt vùng khuôn mặt bằng OpenCV trước khi đưa vào ResNet

    # Đóng băng một phần tầng dưới của 3 Pretrained Backbones để vừa VRAM Colab & chống overfit
    freeze_text_layers: int = 6     # Đóng băng 6/12 tầng đầu của RoBERTa/BERT
    freeze_audio_layers: int = 6    # Đóng băng CNN extractor + 6/12 tầng đầu của Wav2Vec2
    freeze_visual_stages: int = 2   # Đóng băng stem + layer1 + layer2 của ResNet18

    # Kiến trúc 6-Stream Cross-Modal Transformer
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    proj_dim: int = 64
    dropout: float = 0.3
    input_dropout: float = 0.15
    modality_dropout: float = 0.15  # Ngẫu nhiên che bớt 1 kênh lúc train để tăng bền vững khi demo thực tế
    deep_infonce: bool = True

    # Trọng số hàm mất mát (Hybrid L1 + Polarity BCE + Emotion BCE + InfoNCE + SupCon)
    aux_cls_weight: float = 0.3     # BCE phân cực Âm/Dương trực tiếp tối ưu ranh giới Acc-2 & F1
    alpha_emo: float = 0.5
    lambda_cl: float = 0.15
    beta_supcon: float = 1.0
    supcon_margin: float = 0.35
    temperature: float = 0.1

    # Huấn luyện trên Google Colab Pro (T4 16GB / L4 24GB / A100 40GB)
    epochs: int = 15
    batch_size: int = 8             # Batch vật lý cho video thô + sóng âm thô
    grad_accum_steps: int = 4       # Hiệu dụng batch_size = 32
    num_workers: int = 4
    log_interval: int = 50
    dry_run_samples: int = 0  # > 0 sẽ cắt nhỏ dataset thật để chạy dry-run kiểm tra tốc độ
    lr: float = 1.5e-4              # LR cho Cross-Modal Transformer & Fusion Heads
    backbone_lr: float = 2e-5       # Differential LR nhỏ cho RoBERTa + Wav2Vec2 + ResNet18
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    lr_scheduler: str = "cosine"    # cosine | plateau
    patience: int = 6
    seed: int = 43
    amp: bool = True

    # Đường dẫn lưu kết quả
    save_model_dir: str = "saved_model"
    viz_dir: str = "visualization/results"
    log_dir: str = "logtrain"
    log_file: str = ""
    auto_version: bool = True
    plot: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(yaml_path: str = None, overrides: dict = None) -> ExperimentConfig:
    """Đọc file cấu hình YAML và cho phép ghi đè tham số từ dòng lệnh."""
    cfg_dict = ExperimentConfig().to_dict()
    if yaml_path:
        with open(yaml_path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        for k, v in loaded.items():
            if k in cfg_dict:
                cfg_dict[k] = v

    if overrides:
        for k, v in overrides.items():
            if v is not None and k in cfg_dict:
                cfg_dict[k] = v

    return ExperimentConfig(**cfg_dict)
