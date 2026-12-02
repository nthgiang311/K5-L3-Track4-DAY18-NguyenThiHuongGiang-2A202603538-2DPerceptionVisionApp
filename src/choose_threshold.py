"""Chọn ngưỡng trên VAL. Quy tắc: báo "hỏng" khi P(rotten) >= t.

Bỏ sót quả hỏng là lỗi đắt nhất -> chọn t có precision(rotten) cao nhất
trong các ngưỡng giữ recall(rotten) >= --min-recall trên val.

  python src/choose_threshold.py
Ghi models/threshold.txt và docs/val-threshold.csv.
"""
from __future__ import annotations

import argparse
import csv

from ultralytics import YOLO

from common import MODEL_PATH, ROOT, THRESHOLD_PATH, list_images, rotten_probs


def stats(y: list[int], p: list[float], t: float) -> dict:
    tp = sum(1 for yi, pi in zip(y, p) if yi and pi >= t)
    fn = sum(1 for yi, pi in zip(y, p) if yi and pi < t)
    fp = sum(1 for yi, pi in zip(y, p) if not yi and pi >= t)
    tn = len(y) - tp - fn - fp
    return {"t": t, "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
            "accuracy": (tp + tn) / len(y), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-recall", type=float, default=0.95)
    args = ap.parse_args()

    val = ROOT / "data" / "fruit" / "val"
    paths = list_images(val)
    y = [int(p.parent.name == "rotten") for p in paths]
    p = rotten_probs(YOLO(str(MODEL_PATH)), paths)

    rows = [stats(y, p, round(t / 100, 2)) for t in range(5, 96, 5)]
    ok = [r for r in rows if r["recall"] >= args.min_recall]
    # hoà precision -> lấy ngưỡng gần 0.5 nhất (tránh ngưỡng cực trị khi val quá dễ)
    best = max(ok, key=lambda r: (r["precision"], -abs(r["t"] - 0.5))) if ok else max(rows, key=lambda r: r["recall"])

    with open(ROOT / "docs" / "val-threshold.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    THRESHOLD_PATH.write_text(f"{best['t']}\n")
    print(f"val: {len(paths)} ảnh. Ngưỡng chọn t={best['t']} -> recall={best['recall']:.3f} "
          f"precision={best['precision']:.3f} accuracy={best['accuracy']:.3f}")
    if not ok:
        print(f"CHÚ Ý: không ngưỡng nào đạt recall >= {args.min_recall} trên val; lấy ngưỡng recall cao nhất.")


if __name__ == "__main__":
    main()
