import os
import torch

from configs.config import ExperimentConfig
from datasets.media_io import decode_audio_full_16k, extract_video_frames, load_audio_waveform, TextTokenizerWrapper
from datasets.raw_video_dataset import make_raw_collate_fn
from evaluation.evaluate import build_model_from_cfg

DEFAULT_EMOTION_NAMES = ["Happy", "Sad", "Angry", "Fear", "Disgust", "Surprise"]
_WHISPER_MODEL = None
_WHISPER_MODEL_SIZE = None
_TOKENIZER_CACHE = {}


def _get_cached_tokenizer(backbone_name: str, max_len: int) -> TextTokenizerWrapper:
    key = (backbone_name, max_len)
    if key not in _TOKENIZER_CACHE:
        _TOKENIZER_CACHE[key] = TextTokenizerWrapper(backbone_name=backbone_name, max_len=max_len)
    return _TOKENIZER_CACHE[key]


def transcribe_media_with_whisper(media_path: str, model_size: str = "small") -> tuple[str, str]:
    """
    Tự động nhận dạng giọng nói đa ngôn ngữ (Tiếng Việt / Tiếng Anh / ...) từ file .mp4 / .wav / .m4a
    bằng OpenAI Whisper và dịch trực tiếp sang tiếng Anh (task='translate') cho RoBERTa-base.
    Trả về: (transcript_en, detected_language).
    """
    global _WHISPER_MODEL, _WHISPER_MODEL_SIZE
    if not media_path or not os.path.exists(media_path):
        return "", ""
    try:
        import whisper
        if _WHISPER_MODEL is None or _WHISPER_MODEL_SIZE != model_size:
            _WHISPER_MODEL = whisper.load_model(model_size)
            _WHISPER_MODEL_SIZE = model_size
        # Giải mã trực tiếp sang mảng float32 16kHz (cắt tối đa 25s đầu để nhanh & khớp đoạn cảm xúc ngắn)
        audio_arr = decode_audio_full_16k(media_path, sample_rate=16000)
        if audio_arr is not None and len(audio_arr) > 0:
            max_w_samples = int(16000 * 25.0)
            inp = audio_arr[:max_w_samples]
        else:
            inp = media_path
        result = _WHISPER_MODEL.transcribe(
            inp,
            task="translate",
            fp16=torch.cuda.is_available(),
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.2,
        )
        text_en = (result.get("text") or "").strip()
        lang = (result.get("language") or "en").strip().lower()
        return text_en, lang
    except Exception:
        return "", ""


class RawMultimodalPredictor:
    """
    Bộ dự đoán End-to-End nhận trực tiếp:
      - File Video (.mp4 / .avi / .mov) -> tách khuôn mặt + tách sóng âm 16kHz + Whisper ASR (nếu chưa nhập chữ)
      - File Ghi âm (.wav / .m4a / .mp3) -> tách sóng âm 16kHz + Whisper ASR
      - Câu văn bản tiếng Anh gõ trực tiếp
    """

    def __init__(self, ckpt_path: str, emotion_names=None, reuse_predictor=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.emotion_names = emotion_names or DEFAULT_EMOTION_NAMES

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = ExperimentConfig(**ckpt["config"])
        self.tokenizer = _get_cached_tokenizer(self.cfg.text_backbone, self.cfg.max_text_len)
        self.collate_fn = make_raw_collate_fn(self.tokenizer)

        arch_sig = (
            self.cfg.mode, self.cfg.text_backbone, self.cfg.audio_backbone,
            self.cfg.visual_backbone, self.cfg.d_model, self.cfg.num_heads,
            self.cfg.num_layers, self.cfg.proj_dim,
        )
        self._arch_sig = arch_sig

        # Nếu checkpoint mới có cùng khung kiến trúc với model đang nạp sẵn, tái sử dụng ngay khung -> chỉ tốn ~1 giây!
        if reuse_predictor is not None and getattr(reuse_predictor, "_arch_sig", None) == arch_sig:
            self.model = reuse_predictor.model
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.to(self.device)
            self.model.eval()
        else:
            # Không tải lại ~925 MB weights pretrained vì toàn bộ trọng số đã nằm trong ckpt["state_dict"]!
            self.model = build_model_from_cfg(self.cfg, num_emotions=len(self.emotion_names), pretrained=False)
            self.model.load_state_dict(ckpt["state_dict"], assign=True)
            self.model.to(self.device)
            self.model.eval()

    @torch.no_grad()
    def predict_raw(self, text: str = "", media_path: str = "", whisper_size: str = "small", threshold: float = 0.5) -> dict:
        transcript = (text or "").strip()
        used_whisper = False
        detected_lang = ""

        if not transcript and media_path and os.path.exists(media_path):
            transcript, detected_lang = transcribe_media_with_whisper(media_path, model_size=whisper_size)
            used_whisper = bool(transcript)

        max_samples = int(self.cfg.audio_sample_rate * self.cfg.max_audio_sec)
        if media_path and os.path.exists(media_path) and self.cfg.mode in ("multimodal", "audio_only"):
            waveform, valid_audio = load_audio_waveform(
                media_path, sample_rate=self.cfg.audio_sample_rate, max_sec=self.cfg.max_audio_sec
            )
        else:
            import numpy as np
            waveform = np.zeros((max_samples,), dtype=np.float32)
            valid_audio = 0

        is_video = bool(media_path) and os.path.splitext(media_path)[1].lower() in (".mp4", ".avi", ".mov", ".mkv", ".webm")
        if is_video and os.path.exists(media_path) and self.cfg.mode in ("multimodal", "visual_only"):
            frames, valid_frames = extract_video_frames(
                media_path,
                num_frames=self.cfg.num_video_frames,
                image_size=self.cfg.image_size,
                detect_face=self.cfg.detect_face,
            )
        else:
            import numpy as np
            frames = np.zeros((self.cfg.num_video_frames, 3, self.cfg.image_size, self.cfg.image_size), dtype=np.float32)
            valid_frames = 0

        item = {
            "uid": "live_input",
            "raw_text": transcript if transcript else "[empty]",
            "audio_waveform": torch.from_numpy(waveform),
            "audio_valid_samples": valid_audio,
            "video_frames": torch.from_numpy(frames),
            "video_valid_frames": valid_frames,
            "sentiment": torch.tensor(0.0, dtype=torch.float32),
            "emotion": torch.zeros(len(self.emotion_names), dtype=torch.float32),
            "has_emotion": False,
        }
        batch = self.collate_fn([item])
        batch_dev = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            outputs = self.model(batch_dev)
        reg_score = float(outputs["sentiment_pred"].squeeze().cpu().item())
        pol_prob = float(torch.sigmoid(outputs["polarity_logit"]).squeeze().cpu().item())
        blended_score = reg_score + float(torch.tanh(outputs["polarity_logit"]).squeeze().cpu().item()) * 0.15
        emo_probs = torch.sigmoid(outputs["emotion_logits"]).squeeze(0).cpu().tolist()

        modalities = []
        if transcript:
            if used_whisper:
                if detected_lang and detected_lang != "en":
                    modalities.append(f"Text (Whisper {detected_lang}→en)")
                else:
                    modalities.append("Text (Whisper ASR)")
            else:
                modalities.append("Text (Nhập trực tiếp)")
        if valid_audio > 0:
            modalities.append(f"Audio 16kHz ({valid_audio / self.cfg.audio_sample_rate:.1f}s)")
        if valid_frames > 0:
            modalities.append(f"Video ({valid_frames} frames)")

        emotions = {name: round(p, 4) for name, p in zip(self.emotion_names, emo_probs)}
        is_positive = blended_score >= 0
        confidence = pol_prob if is_positive else (1.0 - pol_prob)

        acc7_level = int(round(max(-3.0, min(3.0, blended_score))))
        acc7_names = {
            -3: "Rất tiêu cực (−3)",
            -2: "Tiêu cực (−2)",
            -1: "Hơi tiêu cực (−1)",
            0: "Trung tính (0)",
            1: "Hơi tích cực (+1)",
            2: "Tích cực (+2)",
            3: "Rất tích cực (+3)",
        }

        return {
            "transcript": transcript,
            "used_whisper": used_whisper,
            "detected_language": detected_lang,
            "modalities_used": modalities,
            "sentiment_score": round(blended_score, 4),
            "raw_reg_score": round(reg_score, 4),
            "sentiment_label": "Tích cực (Positive)" if is_positive else "Tiêu cực (Negative)",
            "polarity_confidence": round(confidence * 100.0, 2),
            "pos_prob": round(pol_prob * 100.0, 2),
            "neg_prob": round((1.0 - pol_prob) * 100.0, 2),
            "acc7_level": acc7_level,
            "acc7_label": acc7_names[acc7_level],
            "emotions_prob": emotions,
            "active_emotions": [k for k, v in emotions.items() if v >= threshold],
        }
