# End-to-End Raw Multimodal Sentiment & Emotion Recognition

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/Transformers-RoBERTa%20%7C%20Wav2Vec2-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Open In Colab](https://img.shields.io/badge/Google%20Colab-Pro%20Ready-F9AB00?logo=googlecolab&logoColor=white)](notebooks/Colab_Pro_Raw_E2E.ipynb)

Hệ thống nhận diện cảm xúc đa phương thức **huấn luyện End-to-End trực tiếp từ dữ liệu thô** (**Video `.mp4` + Sóng âm `.wav` 16kHz + Văn bản tiếng Anh**), thay vì phụ thuộc vào đặc trưng trích xuất sẵn (`.pkl` như GloVe / COVAREP / FACET).

---

## 1. Điểm nổi bật của kiến trúc

1. **3 Pretrained Backbones huấn luyện End-to-End** (Differential Learning Rate: `backbone_lr = 2e-5`, `lr = 1.5e-4`):
   - **Text:** `roberta-base` fine-tune trực tiếp trên câu lời thoại thô (tự động đóng băng `8` layer đầu).
   - **Audio:** `facebook/wav2vec2-base` fine-tune trực tiếp trên sóng âm `16kHz` mono (tối đa `6.0s`, đóng băng `8` layer đầu).
   - **Visual:** `resnet18` (ImageNet) kết hợp cắt khuôn mặt tự động bằng OpenCV Haar Cascade trên `12` khung hình RGB `224×224` (đóng băng `2` stage đầu).
2. **Hợp nhất & Học tương phản đa phương thức**:
   - **6-Stream Cross-Modal Transformer** (`d_model = 128`, `num_heads = 4`, `num_layers = 2`) + **Attention Pooling**.
   - **Modality Dropout (`0.25`)**: Giúp mô hình vẫn dự đoán ổn định khi thiếu một hoặc nhiều phương thức lúc suy luận (ví dụ chỉ nhập text hoặc chỉ tải audio).
   - **Hybrid Loss:** `L1Loss (MAE)` + `Polarity BCE (aux_cls_weight = 0.3)` + `Deep InfoNCE (lambda_cl = 0.15)` + `Margin SupCon (beta_supcon = 1.0, margin = 0.35, temperature = 0.1)`.
3. **Tiền xử lý tăng tốc cho Google Colab Pro**:
   - Hỗ trợ cache sẵn sóng âm `.wav` 16kHz (`--extract-wav`) và cache khung hình khuôn mặt JPEG `.npz` (`--extract-frames`) lên SSD Colab để tăng tốc đọc dữ liệu.
4. **Web Demo thực tế (`app_demo.py`)**:
   - Cho phép nhập trực tiếp câu tiếng Anh hoặc tải lên file `.mp4` / `.wav` / `.m4a` (tích hợp **OpenAI Whisper ASR** tự động tách lời thoại từ video/audio).
   - Hỗ trợ cả **Gradio** (`--share` tạo link public trên Colab) và **Flask** (chạy offline local).

---

## 2. Kết quả thực nghiệm (Test Set)

Trích từ `visualization/results/summary_comparison.csv` (9 lần chạy qua các phiên bản `V1`, `V2`, `V3`):

| Rank | Experiment | Version | Best Epoch | MAE ↓ | Corr ↑ | Acc-2 (%) ↑ | F1 (%) ↑ | Acc-7 (%) ↑ | Time (min) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `unimodal_raw_text_v2_v1` | V2 | 3 | 0.5241 | **0.7961** | **87.37** | **87.31** | 52.35 | 4.0 |
| 2 | `unimodal_raw_text_v1` | V1 | 3 | **0.5147** | 0.7939 | 87.15 | 87.22 | 53.70 | 6.4 |
| 3 | `unimodal_raw_text_v3_v1` | V3 | 7 | 0.5253 | 0.7944 | 86.87 | 86.87 | 53.34 | 5.1 |
| 4 | `proposed_raw_e2e_v1` | V1 | 3 | 0.5150 | 0.7890 | 86.85 | 86.76 | **54.65** | 79.2 |
| 5 | `baseline_raw_e2e_v1` | V1 | 3 | 0.5182 | 0.7885 | 86.71 | 86.61 | **54.65** | 78.5 |
| 6 | `proposed_raw_e2e_v3_v1` | V3 | 4 | 0.5268 | 0.7822 | 86.54 | 86.49 | 54.09 | 54.5 |
| 7 | `proposed_raw_e2e_v2_v1` | V2 | 4 | 0.5181 | 0.7901 | 86.49 | 86.45 | 54.52 | 56.1 |
| 8 | `baseline_raw_e2e_v2_v1` | V2 | 4 | 0.5184 | 0.7875 | 86.27 | 86.25 | 54.32 | 55.5 |
| 9 | `baseline_raw_e2e_v3_v1` | V3 | 4 | 0.5337 | 0.7764 | 85.99 | 85.89 | 53.81 | 54.0 |

> Mô hình đa phương thức (`proposed_raw_e2e` / `baseline_raw_e2e`) đạt độ phân giải cảm xúc **7 mức (`Acc-7`) cao nhất (54.65%)**, trong khi `unimodal_raw_text` dẫn đầu ở phân loại nhị phân (`Acc-2` = **87.37%**) nhờ thời gian hội tụ nhanh và ít nhiễu hơn.

---

## 3. Cấu trúc thư mục

```text
e2e-multimodal-sentiment/
├── configs/                # Cấu hình ExperimentConfig & loader YAML
├── datasets/               # Đọc dữ liệu thô, xử lý media (WAV/OpenCV face crop)
├── experiments/            # File YAML cho các thí nghiệm (unimodal / baseline / proposed)
├── models/                 # Kiến trúc RawMultimodalNet, Transformer layers & Hybrid losses
├── training/               # Vòng lặp huấn luyện, AMP, Scheduler & Metrics
├── evaluation/             # Đánh giá checkpoint & tổng hợp bảng Ablation
├── inference/              # Predictor cho dữ liệu thô & tích hợp Whisper ASR
├── notebooks/              # Notebook chạy trực tiếp trên Google Colab Pro
├── scripts/                # Tiền xử lý dữ liệu & trích xuất cache (.wav / .npz)
├── tests/                  # Unit tests kiểm thử pipeline offline
├── visualization/          # Vẽ biểu đồ & báo cáo EDA (eda_report/)
├── app_demo.py             # Web Demo (Gradio / Flask)
├── main.py                 # Entry point huấn luyện từng cấu hình
├── main_ablation.py        # Entry point chạy 5 cấu hình Ablation Study
├── eval_best_model.py      # Đánh giá nhanh một checkpoint .pt
└── requirements.txt        # Danh sách thư viện phụ thuộc
```

---

## 4. Cài đặt

```bash
git clone https://github.com/Hoabs04/e2e-multimodal-sentiment.git
cd e2e-multimodal-sentiment
pip install -r requirements.txt
```

> Cần cài sẵn `ffmpeg` để trích xuất âm thanh từ video `.mp4` (Google Colab đã cài sẵn).

---

## 5. Cấu trúc dữ liệu thô đầu vào

Hỗ trợ chuẩn **CMU-MOSI / CMU-MOSEI Raw**:

```text
raw_data/
├── label.csv              # Cột: video_id, clip_id, text, label, mode (train/valid/test)
└── Raw/
    └── <video_id>/
        └── <clip_id>.mp4
```

Hoặc dùng file metadata tùy chỉnh với các cột: `video_path, text, sentiment, split`.

---

## 6. Hướng dẫn sử dụng

### Chạy trên Google Colab Pro (Khuyến nghị GPU L4 / A100 / T4)
Mở trực tiếp notebook [`notebooks/Colab_Pro_Raw_E2E.ipynb`](notebooks/Colab_Pro_Raw_E2E.ipynb) hoặc chạy bằng CLI:

```bash
# 1. Tiền trích xuất sóng âm 16kHz & khung hình khuôn mặt (.npz) ra SSD Colab
python scripts/prepare_raw_data.py \
  --raw-root /content/raw_data \
  --extract-wav --wav-cache /content/wav_cache_16k \
  --extract-frames --frames-cache /content/frames_cache

# 2. Huấn luyện 3 cấu hình chính
python main.py --config experiments/unimodal_raw_text.yaml \
  --raw-data-root /content/raw_data

python main.py --config experiments/baseline_raw_e2e.yaml \
  --raw-data-root /content/raw_data \
  --audio-cache-dir /content/wav_cache_16k \
  --frames-cache-dir /content/frames_cache

python main.py --config experiments/proposed_raw_e2e.yaml \
  --raw-data-root /content/raw_data \
  --audio-cache-dir /content/wav_cache_16k \
  --frames-cache-dir /content/frames_cache
```

### Chạy Ablation Study (5 cấu hình)
```bash
python main_ablation.py \
  --raw-data-root /content/raw_data \
  --audio-cache-dir /content/wav_cache_16k
```

### Đánh giá lại checkpoint tốt nhất
```bash
python eval_best_model.py \
  --ckpt saved_model/proposed_raw_e2e_v1_best.pt \
  --raw-data-root /content/raw_data
```

### Mở Web Demo
```bash
# Gradio (Colab Pro - tạo link public)
python app_demo.py --ui gradio --share

# Flask (chạy local khi đã đặt checkpoint .pt vào saved_model/)
python app_demo.py --ui flask --port 5001
```

---

## 7. Kiểm thử nhanh Offline (không cần tải backbone HuggingFace)

```bash
python -m unittest discover -s tests -v
python main.py --synthetic --offline-tiny --epochs 2
```
