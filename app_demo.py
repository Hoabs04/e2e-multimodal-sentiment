"""
Web Demo Đa Phương Thức Dữ Liệu Thô (End-to-End Raw Video + Audio + Text):
- Hỗ trợ Flask (mặc định offline/laptop — giao diện hiện đại, đầy đủ biểu đồ 6 cảm xúc, bảng 12 mô hình & gallery ảnh thật).
- Hỗ trợ Gradio (`--ui gradio` hoặc `--share` trên Google Colab Pro tạo public link trực tiếp).
"""
import argparse
import gc
import os
import re
import tempfile
import threading
import time

import torch

from inference.raw_predictor import RawMultimodalPredictor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVED_MODEL_DIR = os.path.join(BASE_DIR, "saved_model")
LOG_DIR = os.path.join(BASE_DIR, "logtrain")
VIZ_DIR = os.path.join(BASE_DIR, "visualization", "results")
EDA_DIR = os.path.join(BASE_DIR, "visualization", "eda_report")

_PREDICTOR_CACHE = {}
_PREDICTOR_LOCK = threading.Lock()


def list_checkpoints() -> list[dict]:
    """Liệt kê checkpoint trong saved_model/ và xếp theo Acc-2 từ cao xuống thấp (khớp với logtrain/)."""
    if not os.path.isdir(SAVED_MODEL_DIR):
        return []
    acc_map = {}
    for row in parse_logs():
        acc_map[row["experiment"]] = row["acc2"]

    pts = [f for f in os.listdir(SAVED_MODEL_DIR) if f.endswith(".pt")]
    items = []
    for fname in pts:
        exp_key = re.sub(r"_best\.pt$", "", fname)
        acc = acc_map.get(exp_key)
        label = f"{fname}  (Acc-2: {acc:.2f}%)" if acc is not None else fname
        items.append({"file": fname, "label": label, "acc2": acc if acc is not None else -1.0})

    items.sort(key=lambda x: (-x["acc2"], x["file"]))
    return items


def get_predictor(ckpt_name: str) -> RawMultimodalPredictor:
    safe_name = os.path.basename(ckpt_name)
    path = os.path.join(SAVED_MODEL_DIR, safe_name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {safe_name}")
    with _PREDICTOR_LOCK:
        if safe_name not in _PREDICTOR_CACHE:
            prev_pred = next(iter(_PREDICTOR_CACHE.values()), None)
            _PREDICTOR_CACHE.clear()
            pred = RawMultimodalPredictor(path, reuse_predictor=prev_pred)
            if prev_pred is not None and pred.model is not prev_pred.model:
                del prev_pred
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            _PREDICTOR_CACHE[safe_name] = pred
        return _PREDICTOR_CACHE[safe_name]


def prewarm_top_checkpoint():
    """Nạp sẵn checkpoint top #1 (Acc-2 cao nhất) vào GPU ngay khi khởi động server."""
    ckpts = list_checkpoints()
    if not ckpts:
        return
    top_file = ckpts[0]["file"]

    def _worker():
        try:
            t0 = time.perf_counter()
            get_predictor(top_file)
            print(f"[Prewarm OK] Đã nạp sẵn {top_file} trong {time.perf_counter() - t0:.2f}s", flush=True)
        except Exception as exc:
            print(f"[Prewarm Skip] {exc}", flush=True)

    threading.Thread(target=_worker, daemon=True).start()


def parse_logs() -> list[dict]:
    rows = []
    if not os.path.isdir(LOG_DIR):
        return rows
    for fname in sorted(os.listdir(LOG_DIR)):
        if not fname.endswith(".log"):
            continue
        with open(os.path.join(LOG_DIR, fname), "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        m = re.search(
            r"Sentiment\s*:\s*MAE=([\d.]+)\s*\|\s*Corr=([\d.]+)\s*\|\s*Acc2=([\d.]+)%\s*\|\s*F1=([\d.]+)%(?:\s*\|\s*Acc7=([\d.]+)%)?",
            txt,
        )
        if not m:
            continue
        ep = re.search(r"Best epoch\s*:\s*(\d+)", txt)
        t_m = re.search(r"Total time\s*:\s*([\d.]+)s", txt)
        exp_name = fname[:-4]
        mode = "unimodal" if "unimodal" in exp_name else ("ablation" if "ablation" in exp_name else "multimodal")
        rows.append({
            "experiment": exp_name,
            "mode": mode,
            "best_epoch": int(ep.group(1)) if ep else "-",
            "mae": float(m.group(1)),
            "corr": float(m.group(2)),
            "acc2": float(m.group(3)),
            "f1": float(m.group(4)),
            "acc7": float(m.group(5)) if m.group(5) else 0.0,
            "time_min": float(t_m.group(1)) / 60.0 if t_m else 0.0,
        })
    rows.sort(key=lambda r: r["acc2"], reverse=True)
    return rows


def list_viz_images() -> list[tuple[str, str]]:
    items = []
    for folder, prefix, candidates in [
        (VIZ_DIR, "results", [
            ("comparison_test_metrics.png", "So sánh chỉ số Test"),
            ("val_curves_comparison_v1.png", "Đường cong Validation V1"),
            ("curves_proposed_raw_e2e_v1.png", "Train/Val Proposed V1"),
            ("cm_proposed_raw_e2e_v1.png", "Confusion Matrix Proposed V1"),
            ("tsne_proposed_raw_e2e_v1.png", "Không gian t-SNE Proposed V1"),
            ("curves_ablation_only_infonce_v1.png", "Ablation: Chỉ InfoNCE"),
        ]),
        (EDA_DIR, "eda", [
            ("eda_sentiment_dist.png", "EDA: Phân bố nhãn Sentiment"),
            ("eda_text_length.png", "EDA: Độ dài câu lời thoại"),
            ("eda_audio_duration.png", "EDA: Thời lượng Audio 16kHz"),
        ]),
    ]:
        for fname, title in candidates:
            if os.path.exists(os.path.join(folder, fname)):
                items.append((f"/viz/{prefix}/{fname}", title))
    return items


def launch_gradio(port: int = 7860, share: bool = False):
    import gradio as gr

    ckpts = list_checkpoints()
    ckpt_choices = [(c["label"], c["file"]) for c in ckpts]

    def _run_infer(ckpt_name, user_text, video_file, audio_file):
        if not ckpt_name:
            return "Chưa có checkpoint trong saved_model/.", "", "", {}
        media = video_file or audio_file or ""
        if not (user_text or "").strip() and not media:
            return "Vui lòng nhập câu tiếng Anh hoặc upload file Video/Audio!", "", "", {}
        t0 = time.perf_counter()
        pred = get_predictor(ckpt_name).predict_raw(text=user_text or "", media_path=media)
        dt = time.perf_counter() - t0
        summary = (
            f"Nhãn cảm xúc : {pred['sentiment_label']}\n"
            f"Điểm hồi quy : {pred['sentiment_score']:+.4f} (thang [-3, +3])\n"
            f"Độ tự tin    : {pred['polarity_confidence']:.2f}%\n"
            f"Kênh sử dụng : {', '.join(pred['modalities_used'])}\n"
            f"Thời gian    : {dt:.2f}s"
        )
        return summary, pred["transcript"], ", ".join(pred["active_emotions"]) or "Không vượt ngưỡng 0.5", pred["emotions_prob"]

    with gr.Blocks(title="End-to-End Raw Multimodal Sentiment Demo") as demo:
        gr.Markdown("## Demo Nhận diện Cảm xúc Đa phương thức (RoBERTa + Wav2Vec2 + ResNet18 + Contrastive)")
        with gr.Row():
            ckpt_dd = gr.Dropdown(choices=ckpt_choices, value=ckpt_choices[0][1] if ckpt_choices else None, label="Chọn Checkpoint (xếp theo Acc-2 cao → thấp)")
        with gr.Row():
            with gr.Column():
                txt_in = gr.Textbox(lines=3, label="Nhập câu tiếng Anh", placeholder="Ví dụ: I really loved how inspiring and clear this presentation was!")
                vid_in = gr.Video(label="Upload Video (.mp4) (Tùy chọn)")
                aud_in = gr.Audio(type="filepath", label="Hoặc Upload / Thu âm (.wav / .m4a) (Tùy chọn)")
                btn = gr.Button("Phân tích Cảm xúc Đa phương thức", variant="primary")
            with gr.Column():
                out_summary = gr.Textbox(lines=5, label="Kết quả Dự đoán")
                out_transcript = gr.Textbox(lines=2, label="Lời thoại sử dụng")
                out_active = gr.Textbox(label="Cảm xúc kích hoạt")
                out_emo = gr.Label(label="Phân bố 6 Cảm xúc")

        btn.click(_run_infer, inputs=[ckpt_dd, txt_in, vid_in, aud_in], outputs=[out_summary, out_transcript, out_active, out_emo])

    demo.launch(server_port=port, share=share)


FLASK_HTML = """<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Demo Nhận Dạng Cảm Xúc Đa Phương Thức — Nhóm 8</title>
  <style>
    :root {
      --bg:#f8fafc; --surface:#ffffff; --card:#ffffff; --border:#e2e8f0;
      --text:#0f172a; --muted:#475569; --accent:#2563eb; --accent2:#1d4ed8;
      --good:#16a34a; --bad:#dc2626; --warn:#d97706;
    }
    * { box-sizing:border-box; }
    body { margin:0; font-family:"Segoe UI",system-ui,-apple-system,sans-serif; background:#ffffff; color:var(--text); min-height:100vh; }
    .wrap { max-width:1180px; margin:0 auto; padding:26px 20px 60px; }
    header { padding-bottom:16px; border-bottom:1px solid var(--border); }
    .brand h1 { margin:0; font-size:1.5rem; color:#0f172a; letter-spacing:-0.01em; }
    .brand p { margin:5px 0 0; color:var(--muted); font-size:0.92rem; }
    .grid { display:grid; grid-template-columns:1.05fr 0.95fr; gap:20px; margin-top:22px; }
    @media (max-width: 900px) { .grid { grid-template-columns:1fr; } }
    .card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:20px; box-shadow:0 4px 16px rgba(15,23,42,0.06); }
    .card h2 { margin:0 0 14px; font-size:1.08rem; color:#0f172a; display:flex; align-items:center; gap:8px; }
    label { display:block; font-size:0.85rem; color:#334155; margin:10px 0 6px; font-weight:600; }
    select, textarea, input[type="file"] {
      width:100%; background:#f8fafc; color:#0f172a; border:1px solid #cbd5e1;
      border-radius:9px; padding:10px 12px; font-size:0.94rem; outline:none;
    }
    select:focus, textarea:focus { border-color:var(--accent); background:#ffffff; }
    .samples { display:flex; flex-wrap:wrap; gap:7px; margin:8px 0 12px; }
    .chip { background:#f1f5f9; border:1px solid #cbd5e1; color:#1e293b; padding:5px 11px; border-radius:999px; font-size:0.8rem; font-weight:500; cursor:pointer; }
    .chip:hover { border-color:var(--accent); background:#eff6ff; color:#1d4ed8; }
    .btn { margin-top:12px; width:100%; background:linear-gradient(135deg,#2563eb,#1d4ed8); color:#fff; border:none; border-radius:10px; padding:12px 18px; font-size:0.97rem; font-weight:700; cursor:pointer; transition:opacity .15s; }
    .btn:hover { opacity:0.92; }
    .btn:disabled { opacity:0.55; cursor:wait; }
    .stats { display:grid; grid-template-columns:repeat(2,1fr); gap:10px; margin-bottom:14px; }
    .stat { background:#f8fafc; border:1px solid var(--border); border-radius:10px; padding:12px; }
    .stat .k { font-size:0.78rem; color:var(--muted); }
    .stat .v { font-size:1.18rem; font-weight:700; margin-top:4px; color:#0f172a; }
    .pos { color:var(--good) !important; } .neg { color:var(--bad) !important; }
    .gauge-wrap { background:#f8fafc; border:1px solid var(--border); border-radius:10px; padding:12px; margin-bottom:14px; }
    .gauge-bar { position:relative; height:12px; border-radius:999px; background:linear-gradient(90deg,#ef4444 0%,#f59e0b 50%,#22c55e 100%); margin-top:8px; }
    .gauge-dot { position:absolute; top:-4px; width:20px; height:20px; border-radius:50%; background:#ffffff; border:3px solid #0f172a; transform:translateX(-50%); box-shadow:0 2px 6px rgba(15,23,42,0.25); }
    .emo-row { margin-bottom:10px; }
    .emo-head { display:flex; justify-content:space-between; font-size:0.86rem; margin-bottom:4px; color:#1e293b; }
    .emo-bg { height:10px; background:#e2e8f0; border-radius:999px; overflow:hidden; }
    .emo-fill-pos { height:100%; border-radius:999px; background:linear-gradient(90deg,#16a34a,#22c55e); }
    .emo-fill-neg { height:100%; border-radius:999px; background:linear-gradient(90deg,#dc2626,#ef4444); }
    .acc7-grid { display:grid; grid-template-columns:repeat(7,1fr); gap:6px; margin:8px 0 14px; }
    .acc7-cell { text-align:center; padding:8px 4px; border-radius:8px; border:1px solid #cbd5e1; background:#f8fafc; font-size:0.78rem; color:#64748b; font-weight:600; }
    .acc7-cell.active-neg { background:#fef2f2; border-color:#dc2626; color:#b91c1c; box-shadow:0 0 0 2px rgba(220,38,38,0.18); }
    .acc7-cell.active-neu { background:#fffbeb; border-color:#d97706; color:#b45309; box-shadow:0 0 0 2px rgba(217,119,6,0.18); }
    .acc7-cell.active-pos { background:#f0fdf4; border-color:#16a34a; color:#15803d; box-shadow:0 0 0 2px rgba(22,163,74,0.18); }
    .meta-note { margin-top:10px; font-size:0.85rem; color:#334155; background:#f8fafc; border-radius:8px; padding:10px 12px; border:1px solid var(--border); line-height:1.55; }
    .empty { color:var(--muted); font-size:0.9rem; padding:32px 12px; text-align:center; border:1px dashed #cbd5e1; border-radius:10px; background:#f8fafc; }
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>🎭 Nhận Dạng Cảm Xúc & Sắc Thái Đa Phương Thức</h1>
      <p>End-to-End Raw Multimodal (RoBERTa-base + Wav2Vec2-base + ResNet18 + 6-Stream Cross-Modal & Contrastive)</p>
    </div>
  </header>

  <div class="grid">
    <section class="card">
      <h2>1. Kiểm thử suy luận trực tiếp</h2>
      <form id="demoForm">
        <label>Chọn Checkpoint (saved_model/)</label>
        <select name="ckpt" id="ckpt">
          {% for c in checkpoints %}
            <option value="{{ c.file }}">{{ c.label }}</option>
          {% endfor %}
        </select>

        <label>Câu tiếng Anh mẫu (bấm để điền nhanh)</label>
        <div class="samples">
          <span class="chip" onclick="setTxt('This movie was genuinely inspiring, heartfelt, and brilliantly acted!')">😍 Tích cực mạnh</span>
          <span class="chip" onclick="setTxt('I was really disappointed with the quality and boring storyline.')">😞 Tiêu cực mạnh</span>
          <span class="chip" onclick="setTxt('And Matt Damon plays Private Ryan in the film.')">😐 Trung tính</span>
          <span class="chip" onclick="setTxt('Oh great, another delay, you are gonna love waiting three hours.')">😏 Mỉa mai</span>
        </div>

        <label>Nhập câu tiếng Anh (bỏ trống nếu upload Video/Audio tiếng Việt hoặc tiếng Anh — Whisper tự dịch)</label>
        <textarea name="text" id="textIn" rows="3" placeholder="Ví dụ: This presentation was super clear and inspiring!"></textarea>

        <label>Tải lên Video (.mp4, .avi, .mov) hoặc Ghi âm tiếng Việt / tiếng Anh (.wav, .m4a, .mp3)</label>
        <input type="file" name="media" accept=".mp4,.avi,.mov,.wav,.m4a,.mp3" />

        <button type="submit" class="btn" id="submitBtn">🔍 Phân tích Cảm xúc Ngay</button>
      </form>
    </section>

    <section class="card">
      <h2>2. Kết quả dự đoán sắc thái & cường độ (Acc-2 / Acc-7)</h2>
      <div id="resultBox">
        <div class="empty">Chọn mẫu câu hoặc tải lên Video / Audio rồi bấm <strong>Phân tích Cảm xúc Ngay</strong> để xem kết quả.</div>
      </div>
    </section>
  </div>
</div>

<script>
function setTxt(s) {
  document.getElementById("textIn").value = s;
}
document.getElementById("demoForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("submitBtn");
  const box = document.getElementById("resultBox");
  btn.disabled = true;
  btn.textContent = "⏳ Đang nạp mô hình & suy luận...";
  box.innerHTML = "<div class='empty'>Đang xử lý đầu vào (lần đầu nạp checkpoint có thể mất ~5–15 giây)...</div>";
  try {
    const fd = new FormData(e.target);
    const res = await fetch("/api/predict_raw", { method: "POST", body: fd });
    const d = await res.json();
    if (!res.ok) {
      box.innerHTML = `<div class="empty" style="color:#dc2626;">Lỗi: ${d.error}</div>`;
      return;
    }
    const cls = d.sentiment_score >= 0 ? "pos" : "neg";
    const pct = Math.max(0, Math.min(100, ((d.sentiment_score + 3) / 6) * 100));
    const posP = (d.pos_prob ?? (d.sentiment_score >= 0 ? d.polarity_confidence : 100 - d.polarity_confidence)).toFixed(2);
    const negP = (d.neg_prob ?? (100 - parseFloat(posP))).toFixed(2);
    const lvl = d.acc7_level ?? Math.round(Math.max(-3, Math.min(3, d.sentiment_score)));
    const levels = [-3, -2, -1, 0, 1, 2, 3];
    const lvlNames = {"-3":"Rất tiêu cực","-2":"Tiêu cực","-1":"Hơi tiêu cực","0":"Trung tính","1":"Hơi tích cực","2":"Tích cực","3":"Rất tích cực"};
    const acc7Html = levels.map(v => {
      let ac = "";
      if (v === lvl) ac = v < 0 ? "active-neg" : (v > 0 ? "active-pos" : "active-neu");
      return `<div class="acc7-cell ${ac}"><div>${v > 0 ? "+" + v : v}</div><div style="font-size:0.65rem;font-weight:500;margin-top:2px;line-height:1.2;">${lvlNames[String(v)]}</div></div>`;
    }).join("");
    box.innerHTML = `
      <div class="stats">
        <div class="stat"><div class="k">Nhãn phân cực (Acc-2)</div><div class="v ${cls}">${d.sentiment_label}</div></div>
        <div class="stat"><div class="k">Điểm Sentiment [−3, +3]</div><div class="v">${d.sentiment_score >= 0 ? "+" : ""}${d.sentiment_score.toFixed(4)}</div></div>
        <div class="stat"><div class="k">Cường độ 7 mức (Acc-7)</div><div class="v ${cls}" style="font-size:1.02rem;">${d.acc7_label || lvl}</div></div>
        <div class="stat"><div class="k">Thời gian phản hồi</div><div class="v">${(d.latency_ms / 1000).toFixed(2)}s</div></div>
      </div>
      <div class="gauge-wrap">
        <div style="display:flex;justify-content:space-between;font-size:0.76rem;color:#475569;"><span>−3.0 (Rất tiêu cực)</span><span>0.0 (Trung tính)</span><span>+3.0 (Rất tích cực)</span></div>
        <div class="gauge-bar"><div class="gauge-dot" style="left:${pct}%"></div></div>
      </div>
      <div style="margin-bottom:8px;font-size:0.88rem;color:#0f172a;font-weight:700;">Xác suất phân cực nhị phân (Polarity Head)</div>
      <div class="emo-row">
        <div class="emo-head"><span>Tích cực (Positive)</span><strong style="color:#15803d;">${posP}%</strong></div>
        <div class="emo-bg"><div class="emo-fill-pos" style="width:${posP}%"></div></div>
      </div>
      <div class="emo-row">
        <div class="emo-head"><span>Tiêu cực (Negative)</span><strong style="color:#b91c1c;">${negP}%</strong></div>
        <div class="emo-bg"><div class="emo-fill-neg" style="width:${negP}%"></div></div>
      </div>
      <div style="margin:12px 0 4px;font-size:0.88rem;color:#0f172a;font-weight:700;">Thang phân loại cường độ 7 mức (Acc-7)</div>
      <div class="acc7-grid">${acc7Html}</div>
      <div class="meta-note">
        <strong>Kênh sử dụng:</strong> ${(d.modalities_used || []).join(" + ") || "Text"}<br/>
        <strong>Điểm hồi quy gốc (L1):</strong> ${d.raw_reg_score >= 0 ? "+" : ""}${d.raw_reg_score.toFixed(4)}<br/>
        ${d.detected_language ? `<strong>Ngôn ngữ giọng nói phát hiện:</strong> ${d.detected_language.toUpperCase()}${d.detected_language !== "en" ? " (đã tự dịch sang tiếng Anh bằng Whisper)" : ""}<br/>` : ""}
        <strong>Lời thoại (EN):</strong> ${d.transcript || "(trống)"}
      </div>`;
  } catch (err) {
    box.innerHTML = `<div class="empty" style="color:#dc2626;">Lỗi kết nối: ${err}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "🔍 Phân tích Cảm xúc Ngay";
  }
});
</script>
</body>
</html>
"""


def create_flask_app():
    from flask import Flask, jsonify, render_template_string, request, send_from_directory

    app = Flask(__name__)

    @app.route("/")
    def index():
        return render_template_string(
            FLASK_HTML,
            checkpoints=list_checkpoints(),
            logs=parse_logs(),
            gallery=list_viz_images(),
        )

    @app.route("/viz/<kind>/<path:filename>")
    def serve_viz(kind, filename):
        folder = VIZ_DIR if kind == "results" else EDA_DIR
        return send_from_directory(folder, filename)

    @app.route("/api/predict_raw", methods=["POST"])
    def api_predict_raw():
        ckpt = request.form.get("ckpt", "")
        text = request.form.get("text", "")
        media_file = request.files.get("media")
        if not ckpt:
            return jsonify({"error": "Chưa có checkpoint nào trong saved_model/."}), 400

        tmp_path = ""
        try:
            if media_file and media_file.filename:
                ext = os.path.splitext(media_file.filename)[1] or ".mp4"
                with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                    tmp_path = tmp.name
                media_file.save(tmp_path)

            if not text.strip() and not tmp_path:
                return jsonify({"error": "Vui lòng nhập câu tiếng Anh hoặc tải lên file Video/Audio."}), 400

            t0 = time.perf_counter()
            pred = get_predictor(ckpt).predict_raw(text=text, media_path=tmp_path)
            pred["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            return jsonify(pred)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    return app


def main():
    parser = argparse.ArgumentParser(description="Khởi chạy Web Demo End-to-End Raw Multimodal")
    parser.add_argument("--ui", type=str, default="flask", choices=["auto", "gradio", "flask"])
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--share", action="store_true", help="Tạo public URL trên Google Colab (Gradio)")
    args = parser.parse_args()

    use_gradio = False
    if args.ui in ("auto", "gradio"):
        try:
            import gradio  # noqa: F401
            use_gradio = True
        except ImportError:
            if args.ui == "gradio":
                raise
            use_gradio = False

    if use_gradio:
        launch_gradio(port=args.port, share=args.share)
    else:
        print(f"=== Khởi động Flask Raw Multimodal Demo tại: http://127.0.0.1:{args.port} ===")
        prewarm_top_checkpoint()
        app = create_flask_app()
        app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
