import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import re
import shutil
import subprocess
import tempfile
import threading
import wave
import numpy as np
import torch
from scipy import signal

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

_FACE_CASCADE_LOCAL = threading.local()


def _get_face_cascade():
    """Mỗi thread giữ một instance CascadeClassifier riêng để tránh lỗi cv2.error khi đa luồng."""
    cascade = getattr(_FACE_CASCADE_LOCAL, "cascade", None)
    if cascade is not None:
        return cascade
    try:
        import cv2
        xml_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(xml_path):
            cascade = cv2.CascadeClassifier(xml_path)
        else:
            cascade = False
    except Exception:
        cascade = False
    _FACE_CASCADE_LOCAL.cascade = cascade
    return cascade


def _detect_face_box(frame_rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """Phát hiện hộp khuôn mặt lớn nhất (kèm lề 25%) trên ảnh thu nhỏ ≤320px để tăng tốc 10-50x."""
    cascade = _get_face_cascade()
    if not cascade:
        return None
    import cv2

    h, w, _ = frame_rgb.shape
    scale = min(1.0, 320.0 / float(max(h, w, 1)))
    if scale < 1.0:
        small = cv2.resize(frame_rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = frame_rgb

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    try:
        faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(24, 24))
    except cv2.error:
        return None
    if len(faces) == 0:
        return None

    sx, sy, sfw, sfh = max(faces, key=lambda b: b[2] * b[3])
    inv = 1.0 / scale
    x, y, fw, fh = int(sx * inv), int(sy * inv), int(sfw * inv), int(sfh * inv)
    pad_w, pad_h = int(fw * 0.25), int(fh * 0.25)
    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(w, x + fw + pad_w)
    y2 = min(h, y + fh + pad_h)
    if x2 > x1 and y2 > y1:
        return (x1, y1, x2, y2)
    return None


def _crop_with_box_or_center(frame_rgb: np.ndarray, box: tuple[int, int, int, int] | None) -> np.ndarray:
    h, w, _ = frame_rgb.shape
    if box is not None:
        x1, y1, x2, y2 = box
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(x1 + 1, min(x2, w))
        y2 = max(y1 + 1, min(y2, h))
        return frame_rgb[y1:y2, x1:x2]

    side = min(h, w)
    y1 = (h - side) // 2
    x1 = (w - side) // 2
    return frame_rgb[y1 : y1 + side, x1 : x1 + side]


def _extract_raw_rgb_frames(
    video_path: str,
    num_frames: int = 12,
    image_size: int = 224,
    detect_face: bool = True,
) -> tuple[list[np.ndarray], int]:
    """Đọc tối ưu `num_frames` khung hình RGB đã crop khuôn mặt & resize (uint8 HxWx3)."""
    if not video_path or not os.path.exists(video_path):
        return [], 0

    try:
        import cv2
    except ImportError:
        return [], 0

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return [], 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    raw_frames = []

    if 0 < total <= 600:
        indices = np.linspace(0, max(0, total - 1), num=num_frames, dtype=int)
        wanted = set(indices.tolist())
        max_target = int(indices[-1])
        grabbed = {}
        for frame_idx in range(max_target + 1):
            ok = cap.grab()
            if not ok:
                break
            if frame_idx in wanted:
                ok_ret, bgr = cap.retrieve()
                if ok_ret and bgr is not None:
                    grabbed[frame_idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for target_idx in indices:
            idx_int = int(target_idx)
            if idx_int in grabbed:
                raw_frames.append(grabbed[idx_int])
    elif total > 600:
        indices = np.linspace(0, max(0, total - 1), num=num_frames, dtype=int)
        last_idx = -1
        last_img = None
        for target_idx in indices:
            if target_idx == last_idx and last_img is not None:
                raw_frames.append(last_img)
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(target_idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                last_idx = int(target_idx)
                last_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                raw_frames.append(last_img)
    else:
        while len(raw_frames) < num_frames * 4:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            raw_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if len(raw_frames) > num_frames:
            idxs = np.linspace(0, len(raw_frames) - 1, num=num_frames, dtype=int)
            raw_frames = [raw_frames[i] for i in idxs]

    cap.release()

    if not raw_frames:
        return [], 0

    valid_count = min(len(raw_frames), num_frames)
    raw_frames = raw_frames[:valid_count]

    face_box = None
    if detect_face:
        probe_indices = []
        for idx in (valid_count // 2, 0, valid_count - 1):
            if idx not in probe_indices:
                probe_indices.append(idx)
        for p_idx in probe_indices:
            face_box = _detect_face_box(raw_frames[p_idx])
            if face_box is not None:
                break

    processed = []
    for frame in raw_frames:
        cropped = _crop_with_box_or_center(frame, face_box)
        resized = cv2.resize(cropped, (image_size, image_size), interpolation=cv2.INTER_AREA)
        processed.append(resized)

    return processed, valid_count


def extract_and_cache_video_frames(
    video_path: str,
    dst_npz_path: str,
    num_frames: int = 12,
    image_size: int = 224,
    detect_face: bool = True,
    jpeg_quality: int = 90,
) -> bool:
    """Tiền trích xuất và nén JPEG các khung hình khuôn mặt vào file .npz nhẹ để train Colab siêu nhanh."""
    try:
        import cv2
    except ImportError:
        return False

    frames_rgb, valid_count = _extract_raw_rgb_frames(
        video_path, num_frames=num_frames, image_size=image_size, detect_face=detect_face
    )
    if not frames_rgb or valid_count == 0:
        return False

    encoded_bytes = []
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    for img in frames_rgb:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, encode_params)
        if not ok:
            return False
        encoded_bytes.append(buf.tobytes())

    parent_dir = os.path.dirname(dst_npz_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    tmp_path = dst_npz_path + ".tmp.npz"
    np.savez(
        tmp_path,
        frames=np.array(encoded_bytes, dtype=object),
        valid_count=np.int32(valid_count),
    )
    os.replace(tmp_path, dst_npz_path)
    return True


def load_cached_video_frames(
    npz_path: str,
    num_frames: int = 12,
    image_size: int = 224,
) -> tuple[np.ndarray, int]:
    """Giải mã nhanh các khung hình JPEG từ cache .npz và chuẩn hóa ImageNet."""
    import cv2

    out = np.zeros((num_frames, 3, image_size, image_size), dtype=np.float32)
    with np.load(npz_path, allow_pickle=True) as data:
        encoded_frames = data["frames"]
        valid_count = min(int(data["valid_count"]), len(encoded_frames), num_frames)

    if valid_count <= 0:
        return out, 0

    decoded = []
    for i in range(valid_count):
        buf = np.frombuffer(encoded_frames[i], dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != image_size or rgb.shape[1] != image_size:
            rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
        decoded.append(rgb)

    if not decoded:
        return out, 0

    valid_count = min(len(decoded), num_frames)
    arr = np.stack(decoded[:valid_count], axis=0).astype(np.float32) / 255.0
    arr = np.transpose(arr, (0, 3, 1, 2))
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    out[:valid_count] = arr
    if valid_count < num_frames:
        out[valid_count:] = arr[-1:]
    return out, valid_count


def extract_video_frames(
    video_path: str,
    num_frames: int = 12,
    image_size: int = 224,
    detect_face: bool = True,
    cached_frames_path: str = None,
) -> tuple[np.ndarray, int]:
    """
    Đọc file video thô (.mp4/.avi/.mov) hoặc từ cache .npz và trích xuất đều `num_frames` khung hình RGB đã chuẩn hóa ImageNet.
    Trả về: (frames_array shape [num_frames, 3, H, W], valid_frame_count).
    """
    if cached_frames_path and os.path.exists(cached_frames_path):
        try:
            frames, vc = load_cached_video_frames(cached_frames_path, num_frames=num_frames, image_size=image_size)
            if vc > 0:
                return frames, vc
        except Exception:
            pass

    out = np.zeros((num_frames, 3, image_size, image_size), dtype=np.float32)
    processed, valid_count = _extract_raw_rgb_frames(
        video_path, num_frames=num_frames, image_size=image_size, detect_face=detect_face
    )
    if not processed or valid_count == 0:
        return out, 0

    arr = np.stack(processed, axis=0).astype(np.float32) / 255.0  # (V, H, W, 3)
    arr = np.transpose(arr, (0, 3, 1, 2))  # (V, 3, H, W)
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    out[:valid_count] = arr
    if valid_count < num_frames:
        out[valid_count:] = arr[-1:]
    return out, valid_count


def _read_wav_pcm(wav_path: str, target_sr: int = 16000) -> np.ndarray:
    """Đọc nhanh file .wav PCM chuẩn bằng thư viện chuẩn Python + scipy resample."""
    with wave.open(wav_path, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw_bytes = wf.readframes(n_frames)

    if sampwidth == 2:
        audio = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw_bytes, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        audio = (np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0

    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    if sr != target_sr and len(audio) > 0:
        gcd = np.gcd(sr, target_sr)
        audio = signal.resample_poly(audio, target_sr // gcd, sr // gcd).astype(np.float32)

    return audio


def resolve_ffmpeg_exe() -> str | None:
    """Tìm đường dẫn ffmpeg trên hệ thống hoặc fallback sang imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def decode_audio_full_16k(media_path: str, sample_rate: int = 16000) -> np.ndarray | None:
    """Giải mã toàn bộ sóng âm 16kHz float32 [-1, 1] cho Whisper ASR mà không cần ffmpeg trên PATH."""
    if not media_path or not os.path.exists(media_path):
        return None
    if media_path.lower().endswith(".wav"):
        try:
            return _read_wav_pcm(media_path, target_sr=sample_rate)
        except Exception:
            pass
    ffmpeg_exe = resolve_ffmpeg_exe()
    if not ffmpeg_exe:
        return None
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_wav = tmp.name
    try:
        cmd = [
            ffmpeg_exe, "-y", "-i", media_path,
            "-vn", "-ac", "1", "-ar", str(sample_rate),
            "-acodec", "pcm_s16le", "-loglevel", "error", tmp_wav,
        ]
        subprocess.run(cmd, check=True, timeout=30)
        return _read_wav_pcm(tmp_wav, target_sr=sample_rate)
    except Exception:
        return None
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass


def load_audio_waveform(
    media_path: str,
    sample_rate: int = 16000,
    max_sec: float = 6.0,
    cached_wav_path: str = None,
) -> tuple[np.ndarray, int]:
    """
    Giải mã sóng âm thô 1D ở `sample_rate` (16kHz) từ file .wav hoặc trực tiếp từ .mp4/.m4a/.mp3.
    Chuẩn hóa zero-mean unit-variance theo chuẩn Wav2Vec2.
    Trả về: (waveform_1d_padded [max_samples], valid_samples).
    """
    max_samples = int(sample_rate * max_sec)
    out = np.zeros((max_samples,), dtype=np.float32)

    src_wav = cached_wav_path if (cached_wav_path and os.path.exists(cached_wav_path)) else None
    audio = None

    if src_wav:
        try:
            audio = _read_wav_pcm(src_wav, target_sr=sample_rate)
        except Exception:
            audio = None

    if audio is None and media_path and os.path.exists(media_path):
        if media_path.lower().endswith(".wav"):
            try:
                audio = _read_wav_pcm(media_path, target_sr=sample_rate)
            except Exception:
                audio = None

        ffmpeg_exe = resolve_ffmpeg_exe()
        if audio is None and ffmpeg_exe:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_wav = tmp.name
            try:
                cmd = [
                    ffmpeg_exe, "-y", "-i", media_path,
                    "-vn", "-ac", "1", "-ar", str(sample_rate),
                    "-acodec", "pcm_s16le", "-loglevel", "error", tmp_wav,
                ]
                subprocess.run(cmd, check=True, timeout=20)
                audio = _read_wav_pcm(tmp_wav, target_sr=sample_rate)
            except Exception:
                audio = None
            finally:
                if os.path.exists(tmp_wav):
                    try:
                        os.remove(tmp_wav)
                    except OSError:
                        pass

        if audio is None:
            try:
                import librosa
                audio, _ = librosa.load(media_path, sr=sample_rate, mono=True, duration=max_sec)
                audio = audio.astype(np.float32)
            except Exception:
                audio = None

    if audio is None or len(audio) == 0:
        return out, 0

    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    valid_len = min(len(audio), max_samples)
    clip = audio[:valid_len]

    std = float(np.std(clip))
    clip = (clip - float(np.mean(clip))) / (std + 1e-6) if std > 1e-6 else (clip - float(np.mean(clip)))
    out[:valid_len] = clip
    return out, valid_len


class TextTokenizerWrapper:
    """
    Bao bọc AutoTokenizer (RoBERTa / BERT) trên Colab Pro, đồng thời có chế độ `tiny-local`
    thuần Python để kiểm thử offline không cần mạng.
    """

    def __init__(self, backbone_name: str = "roberta-base", max_len: int = 96, local_vocab_size: int = 4096):
        self.backbone_name = backbone_name
        self.max_len = max_len
        self.local_vocab_size = local_vocab_size
        self.hf_tokenizer = None

        if backbone_name != "tiny-local":
            from transformers import AutoTokenizer
            try:
                self.hf_tokenizer = AutoTokenizer.from_pretrained(backbone_name, local_files_only=True)
            except Exception:
                self.hf_tokenizer = AutoTokenizer.from_pretrained(backbone_name)

    def encode_batch(self, texts: list[str]) -> dict[str, torch.Tensor]:
        clean_texts = [str(t).strip() if t is not None else "" for t in texts]
        if self.hf_tokenizer is not None:
            enc = self.hf_tokenizer(
                clean_texts,
                padding=True,
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt",
            )
            return {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
            }

        # Chế độ tiny-local (offline unit test)
        seqs = []
        for t in clean_texts:
            tokens = re.findall(r"\w+|[^\w\s]", t.lower())[: self.max_len - 2]
            ids = [1] + [2 + (sum(ord(c) * (i + 1) for i, c in enumerate(tok)) % (self.local_vocab_size - 4)) for tok in tokens] + [2]
            seqs.append(ids)

        max_l = max(len(s) for s in seqs) if seqs else 2
        input_ids = torch.zeros((len(seqs), max_l), dtype=torch.long)
        attn_mask = torch.zeros((len(seqs), max_l), dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            attn_mask[i, : len(s)] = 1
        return {"input_ids": input_ids, "attention_mask": attn_mask}
