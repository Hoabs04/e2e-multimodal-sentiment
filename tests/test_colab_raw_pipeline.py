import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import wave
import numpy as np
import torch

from configs.config import ExperimentConfig, load_config
from datasets.data_module import build_raw_dataloaders
from datasets.raw_video_dataset import RawMultimodalDataset, parse_raw_metadata
from evaluation.evaluate import run_single_experiment
from inference.raw_predictor import RawMultimodalPredictor
from models.losses import HybridMultimodalLoss
from models.raw_multimodal_net import EndToEndRawMultimodalModel
from scripts.prepare_raw_data import extract_frames_cache, generate_demo_raw_folder
import app_demo


class TestEndToEndRawPipeline(unittest.TestCase):
    def test_yaml_configs_load_properly(self):
        for fname, exp_mode, min_cl in [
            ("unimodal_raw_text.yaml", "text_only", 0.0),
            ("baseline_raw_e2e.yaml", "multimodal", 0.0),
            ("proposed_raw_e2e.yaml", "multimodal", 0.15),
        ]:
            cfg = load_config(os.path.join("experiments", fname))
            self.assertEqual(cfg.mode, exp_mode)
            self.assertAlmostEqual(cfg.lambda_cl, min_cl)
            self.assertEqual(cfg.text_backbone, "roberta-base")
            self.assertEqual(cfg.audio_backbone, "facebook/wav2vec2-base")
            self.assertEqual(cfg.visual_backbone, "resnet18")
            self.assertEqual(cfg.log_dir, "logtrain")

    def test_notebook_is_valid_json(self):
        nb_path = os.path.join("notebooks", "Colab_Pro_Raw_E2E.ipynb")
        self.assertTrue(os.path.exists(nb_path))
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertGreaterEqual(len(nb.get("cells", [])), 6)

    def test_all_four_modes_forward_and_backward(self):
        cfg = ExperimentConfig(
            synthetic=True,
            text_backbone="tiny-local",
            audio_backbone="tiny-local",
            visual_backbone="tiny-local",
            d_model=64,
            num_heads=4,
            num_layers=1,
            batch_size=4,
            num_workers=0,
            image_size=64,
            num_video_frames=6,
            max_audio_sec=1.5,
        )
        loaders, _ = build_raw_dataloaders(cfg)
        batch = next(iter(loaders["train"]))

        for mode in ("multimodal", "text_only", "audio_only", "visual_only"):
            model = EndToEndRawMultimodalModel(
                text_backbone="tiny-local",
                audio_backbone="tiny-local",
                visual_backbone="tiny-local",
                d_model=64,
                num_heads=4,
                num_layers=1,
                mode=mode,
            )
            groups = model.get_parameter_groups(backbone_lr=2e-5, head_lr=1.5e-4, weight_decay=0.01)
            self.assertGreaterEqual(len(groups), 2)

            criterion = HybridMultimodalLoss(aux_cls_weight=0.3, lambda_cl=0.15, beta_supcon=1.0)
            outputs = model(batch)
            self.assertEqual(outputs["sentiment_pred"].shape, (4, 1))
            self.assertEqual(outputs["polarity_logit"].shape, (4, 1))
            self.assertEqual(outputs["emotion_logits"].shape, (4, 6))

            loss, details = criterion(outputs, batch["sentiment"], batch["emotion"], has_emotion=True)
            self.assertFalse(torch.isnan(loss).item(), f"NaN loss at mode={mode}")
            loss.backward()
            has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())
            self.assertTrue(has_grad, f"No gradient at mode={mode}")
            if mode == "multimodal":
                self.assertGreater(details["loss_infonce"], 0.0)

    def test_disk_raw_training_predictor_and_web_api(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_root = os.path.join(tmpdir, "raw_mosi")
            save_dir = os.path.join(tmpdir, "saved_model")
            log_dir = os.path.join(tmpdir, "logtrain")
            viz_dir = os.path.join(tmpdir, "viz")

            generate_demo_raw_folder(raw_root, n_per_split=6, sample_rate=16000)

            cfg = ExperimentConfig(
                exp_name="test_raw_e2e",
                raw_data_root=raw_root,
                synthetic=False,
                mode="multimodal",
                text_backbone="tiny-local",
                audio_backbone="tiny-local",
                visual_backbone="tiny-local",
                d_model=32,
                num_heads=4,
                num_layers=1,
                proj_dim=32,
                image_size=64,
                num_video_frames=6,
                max_audio_sec=1.5,
                epochs=2,
                batch_size=3,
                grad_accum_steps=2,
                num_workers=0,
                amp=False,
                save_model_dir=save_dir,
                log_dir=log_dir,
                viz_dir=viz_dir,
                plot=False,
            )
            metrics, ckpt_path = run_single_experiment(cfg)
            self.assertIn("acc2", metrics)
            self.assertTrue(os.path.exists(ckpt_path))

            log_files = [f for f in os.listdir(log_dir) if f.endswith(".log")]
            self.assertEqual(len(log_files), 1)

            # Kiểm thử Predictor trực tiếp trên câu tiếng Anh + file .wav thật
            predictor = RawMultimodalPredictor(ckpt_path)
            res_txt = predictor.predict_raw(text="I really loved this wonderful presentation!")
            self.assertIn("sentiment_score", res_txt)
            self.assertIn("Text (Nhập trực tiếp)", res_txt["modalities_used"])

            sample_wav = os.path.join(raw_root, "Raw", "vid_test", "000.wav")
            res_media = predictor.predict_raw(text="Great talk!", media_path=sample_wav)
            self.assertTrue(any("Audio 16kHz" in m for m in res_media["modalities_used"]))

            # Kiểm thử Flask Web Demo upload file + text
            old_saved = app_demo.SAVED_MODEL_DIR
            old_log = app_demo.LOG_DIR
            app_demo.SAVED_MODEL_DIR = save_dir
            app_demo.LOG_DIR = log_dir
            app_demo._PREDICTOR_CACHE.clear()
            try:
                flask_app = app_demo.create_flask_app()
                client = flask_app.test_client()
                r_home = client.get("/")
                self.assertEqual(r_home.status_code, 200)

                with open(sample_wav, "rb") as wf:
                    wav_bytes = wf.read()
                r_pred = client.post(
                    "/api/predict_raw",
                    data={
                        "ckpt": os.path.basename(ckpt_path),
                        "text": "Awesome voice and great energy!",
                        "media": (io.BytesIO(wav_bytes), "clip.wav"),
                    },
                    content_type="multipart/form-data",
                )
                self.assertEqual(r_pred.status_code, 200)
                payload = r_pred.get_json()
                self.assertIn("sentiment_label", payload)
            finally:
                app_demo.SAVED_MODEL_DIR = old_saved
                app_demo.LOG_DIR = old_log
                app_demo._PREDICTOR_CACHE.clear()

    def test_prepare_raw_data_cli_and_frames_cache(self):
        res = subprocess.run(
            [sys.executable, os.path.join("scripts", "prepare_raw_data.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--extract-frames", res.stdout)

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_root = os.path.join(tmpdir, "raw_mosi")
            frames_cache = os.path.join(tmpdir, "frames_cache")
            generate_demo_raw_folder(raw_root, n_per_split=2, sample_rate=16000)

            splits = parse_raw_metadata(raw_root)
            sample_vpath = splits["train"][0]["video_path"]
            if sample_vpath.endswith(".avi"):
                extract_frames_cache(raw_root, frames_cache, num_frames=6, image_size=64, detect_face=False, workers=2)
                npz_files = [f for f in os.listdir(frames_cache) if f.endswith(".npz")]
                self.assertGreater(len(npz_files), 0)

                ds = RawMultimodalDataset(
                    splits["train"],
                    num_video_frames=6,
                    image_size=64,
                    detect_face=False,
                    frames_cache_dir=frames_cache,
                    mode="multimodal",
                )
                item = ds[0]
                self.assertEqual(item["video_frames"].shape, (6, 3, 64, 64))
                self.assertGreater(item["video_valid_frames"], 0)

    def test_text_only_skips_heavy_video_allocation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_root = os.path.join(tmpdir, "raw_mosi")
            generate_demo_raw_folder(raw_root, n_per_split=2, sample_rate=16000)
            splits = parse_raw_metadata(raw_root)
            ds = RawMultimodalDataset(splits["train"], num_video_frames=12, image_size=224, mode="text_only")
            item = ds[0]
            self.assertEqual(item["video_frames"].shape, (1, 3, 1, 1))
            self.assertEqual(item["audio_waveform"].shape, (1600,))
            self.assertEqual(item["video_valid_frames"], 0)
            self.assertEqual(item["audio_valid_samples"], 0)

    def test_dry_run_limits_dataset_samples(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_root = os.path.join(tmpdir, "raw_mosi")
            generate_demo_raw_folder(raw_root, n_per_split=6, sample_rate=16000)
            cfg = ExperimentConfig(
                raw_data_root=raw_root,
                synthetic=False,
                text_backbone="tiny-local",
                audio_backbone="tiny-local",
                visual_backbone="tiny-local",
                batch_size=2,
                num_workers=0,
                dry_run_samples=4,
            )
            loaders, _ = build_raw_dataloaders(cfg)
            self.assertEqual(len(loaders["train"].dataset), 4)
            self.assertEqual(len(loaders["val"].dataset), 4)
            self.assertEqual(len(loaders["test"].dataset), 4)


if __name__ == "__main__":
    unittest.main()
