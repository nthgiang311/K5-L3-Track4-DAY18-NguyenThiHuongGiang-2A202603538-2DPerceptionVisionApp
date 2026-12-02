"""Đo MỘT LẦN trên test (nguồn B) với model + ngưỡng đã chốt trên val.

  python src/evaluate.py
Ghi docs/test-metrics.txt, docs/test-predictions.csv và ảnh lỗi vào docs/errors/.
"""
from __future__ import annotations

import csv
import shutil
from collections import Counter

from PIL import Image
from ultralytics import YOLO

from common import FRUITS, MODEL_PATH, ROOT, list_images, load_threshold, rotten_probs


def main() -> None:
    test = ROOT / "data" / "fruit_test"
    t = load_threshold()
    paths = list_images(test)
    probs = rotten_probs(YOLO(str(MODEL_PATH)), paths)

    rows = []
    for path, p in zip(paths, probs):
        true = path.parent.name
        fruit = next(f for f in FRUITS if f"_{f}_" in path.name)
        pred = "rotten" if p >= t else "fresh"
        rows.append({"file": path.name, "fruit": fruit, "true": true, "pred": pred, "p_rotten": round(p, 4)})

    c = Counter((r["true"], r["pred"]) for r in rows)
    tp, fn = c["rotten", "rotten"], c["rotten", "fresh"]
    fp, tn = c["fresh", "rotten"], c["fresh", "fresh"]
    n = len(rows)
    acc, rec, prec = (tp + tn) / n, tp / max(tp + fn, 1), tp / max(tp + fp, 1)

    lines = [f"model={MODEL_PATH.relative_to(ROOT).as_posix()} threshold={t} test_images={n} (nguồn B)",
             f"Recall(rotten) = {rec:.4f}", f"Precision(rotten) = {prec:.4f}", f"Accuracy = {acc:.4f}",
             "Confusion (hàng = thật, cột = dự đoán): fresh rotten",
             f"  fresh  {tn:5d} {fp:5d}", f"  rotten {fn:5d} {tp:5d}", "Theo loại quả:"]
    for f in FRUITS:
        sub = [r for r in rows if r["fruit"] == f]
        if sub:
            ok = sum(r["true"] == r["pred"] for r in sub)
            rot = [r for r in sub if r["true"] == "rotten"]
            rr = sum(r["pred"] == "rotten" for r in rot) / max(len(rot), 1)
            lines.append(f"  {f:7s} n={len(sub):4d} accuracy={ok / len(sub):.4f} recall_rotten={rr:.4f}")

    docs = ROOT / "docs"
    (docs / "test-metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(docs / "test-predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    err_dir = docs / "errors"
    shutil.rmtree(err_dir, ignore_errors=True)
    err_dir.mkdir(parents=True)
    errors = sorted((r for r in rows if r["true"] != r["pred"]), key=lambda r: -abs(r["p_rotten"] - t))
    for i, r in enumerate(errors, 1):
        im = Image.open(test / r["true"] / r["file"]).convert("RGB")
        im.thumbnail((400, 400))
        im.save(err_dir / f'{i:02d}_{r["fruit"]}_that-{r["true"]}_doan-{r["pred"]}_p{r["p_rotten"]:.2f}.jpg', quality=85)
    print("\n".join(lines))
    print(f"\n{len(errors)} lỗi -> docs/errors/ (sắp xếp: sai tự tin nhất trước)")


if __name__ == "__main__":
    main()
