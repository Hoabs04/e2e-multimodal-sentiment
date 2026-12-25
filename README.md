# Học Máy 2 — End-to-End Raw Multimodal Sentiment & Emotion Recognition (Colab Pro)

Phiên bản nâng cấp huấn luyện **trực tiếp từ dữ liệu thô (Video `.mp4` + Sóng âm `.wav` 16kHz + Câu lời thoại tiếng Anh)** dành cho **Google Colab Pro**, tách biệt hoàn toàn với bản dự phòng `e:\Học máy`.

## 1. Điểm nâng cấp cốt lõi so với bản `.pkl` (GloVe + COVAREP + FACET)
1. **3 Pretrained Backbones huấn luyện End-to-End**:
   - **Text**: `roberta-base` (hoặc `bert-base-uncased`) fine-tune trực tiếp trên văn bản thô với Differential Learning Rate (`backbone_lr = 2e-5`).
   - **Audio**: `facebook/wav2vec2-base` fine-tune trực tiếp trên sóng âm 16kHz trích từ video `.mp4`.
   - **Visual**: `resnet18` (ImageNet + cắt khuôn mặt tự động bằng OpenCV Haar Cascade) trên chuỗi khung hình RGB.
2. **Hợp nhất & Học tương phản nâng cao**:
   - **6-Stream Cross-Modal Transformer** + **Attention Pooling** (tự động nhấn mạnh từ khóa và khung hình biểu cảm).
   - **Modality Dropout (`0.15`)**: Giúp mô hình hoạt động chính xác ngay cả khi người dùng chỉ gõ văn bản hoặc chỉ tải file ghi âm lúc Demo.
   - **Hybrid Loss**: `L1Loss (MAE)` + `Polarity BCE (tối ưu trực tiếp Acc-2 & F1)` + `Deep InfoNCE` + `Margin SupCon`.
3. **Web Demo thực tế (`app_demo.py`)**:
   - Cho phép **nhập trực tiếp câu tiếng Anh** hoặc **upload file video `.mp4` / ghi âm `.wav`, `.m4a` ngoài đời thực** (tích hợp **OpenAI Whisper ASR** tự tách lời thoại từ video!).
   - Hỗ trợ cả **Gradio** (`--share` tạo link public trên Colab Pro) lẫn **Flask** (chạy offline trên laptop sau khi tải checkpoint `.pt` từ Colab về `saved_model/`).

---

## 2. Cấu trúc dữ liệu thô đầu vào (Chuẩn MMSA CMU-MOSI / CMU-MOSEI Raw)
Đặt bộ dữ liệu thô theo cấu trúc chuẩn:
```text
raw_data/
├── label.csv                  # Cột: video_id, clip_id, text, label, mode (train/valid/test)
└── Raw/
    └── <video_id>/
        └── <clip_id>.mp4
```
Hoặc dùng `metadata.csv` tùy chỉnh có các cột: `video_path, text, sentiment, split`.

---

## 3. Hướng dẫn chạy trên Google Colab Pro
1. Upload thư mục `Học Máy 2` lên Google Drive (`/content/drive/MyDrive/Học Máy 2`).
2. Mở file `notebooks/Colab_Pro_Raw_E2E.ipynb` bằng Google Colab Pro (chọn Runtime GPU **L4** hoặc **A100** / **T4**) và chạy lần lượt các ô!
3. Hoặc chạy bằng lệnh CLI:
   ```bash
   # Tiền trích xuất sóng âm 16kHz ra SSD để tăng tốc đọc gấp 3-4 lần
   python scripts/prepare_raw_data.py --raw-root /content/raw_data --extract-wav --wav-cache /content/wav_cache_16k

   # Huấn luyện 3 cấu hình
   python main.py --config experiments/unimodal_raw_text.yaml --raw-data-root /content/raw_data --audio-cache-dir /content/wav_cache_16k
   python main.py --config experiments/baseline_raw_e2e.yaml --raw-data-root /content/raw_data --audio-cache-dir /content/wav_cache_16k
   python main.py --config experiments/proposed_raw_e2e.yaml --raw-data-root /content/raw_data --audio-cache-dir /content/wav_cache_16k

   # Mở Web Demo nhận trực tiếp chữ & video .mp4
   python app_demo.py --ui gradio --share
   ```

## 4. Kiểm thử nhanh Offline trên Laptop (không cần tải 2GB model HuggingFace)
```powershell
python -m unittest discover -s tests -v
python main.py --synthetic --offline-tiny --epochs 2
python app_demo.py --ui flask --port 5001
```
