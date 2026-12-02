"""App Gradio: chụp/tải nhiều ảnh quả -> mỗi quả Tươi / Hỏng / Không chắc,
đếm số quả cần loại bỏ.

  python src/app.py     # mở http://127.0.0.1:7860
"""
from __future__ import annotations

import gradio as gr
from ultralytics import YOLO

from common import MODEL_PATH, load_threshold, rotten_probs

MODEL = YOLO(str(MODEL_PATH))
T = load_threshold()
MARGIN = 0.15  # |P(rotten) - t| < MARGIN -> "Không chắc", nhờ người kiểm lại


def decide(p: float) -> str:
    if abs(p - T) < MARGIN:
        return "KHÔNG CHẮC"
    return "HỎNG" if p >= T else "TƯƠI"


def check(files):
    if not files:
        return [], "Hãy tải lên ít nhất một ảnh."
    paths = [f if isinstance(f, str) else f.name for f in files]
    probs = rotten_probs(MODEL, paths)
    labels = [decide(p) for p in probs]
    gallery = [(path, f"#{i} {lab} · P(hỏng)={p:.2f}") for i, (path, lab, p) in enumerate(zip(paths, labels, probs), 1)]
    n_bad, n_unsure = labels.count("HỎNG"), labels.count("KHÔNG CHẮC")
    bad_ids = ", ".join(f"#{i}" for i, lab in enumerate(labels, 1) if lab == "HỎNG") or "không có"
    unsure_ids = ", ".join(f"#{i}" for i, lab in enumerate(labels, 1) if lab == "KHÔNG CHẮC") or "không có"
    summary = (
        f"### {len(paths)} quả: {labels.count('TƯƠI')} tươi · {n_bad} hỏng · {n_unsure} không chắc\n"
        f"- **Loại bỏ:** {bad_ids}\n- **Kiểm tra lại bằng tay:** {unsure_ids}\n"
    )
    if len(paths) and n_bad / len(paths) > 0.3:
        summary += "\n⚠️ **Cảnh báo:** hơn 30% số quả bị hỏng, nên kiểm tra cả lô hàng."
    summary += f"\n\n<sub>Ngưỡng t={T} (chọn trên val để recall hỏng ≥ 0.95). Chỉ hỗ trợ táo, chuối, cam.</sub>"
    return gallery, summary


with gr.Blocks(title="Kiểm tra trái cây tươi / hỏng") as demo:
    gr.Markdown("# 🍎🍌🍊 Kiểm tra trái cây tươi / hỏng\nTải ảnh từng quả (táo, chuối, cam). Mỗi ảnh một quả.")
    inp = gr.File(file_count="multiple", file_types=["image"], label="Ảnh quả")
    btn = gr.Button("Kiểm tra", variant="primary")
    out_sum = gr.Markdown()
    out_gal = gr.Gallery(label="Kết quả", columns=4, height="auto")
    btn.click(check, inp, [out_gal, out_sum])

if __name__ == "__main__":
    demo.launch()
