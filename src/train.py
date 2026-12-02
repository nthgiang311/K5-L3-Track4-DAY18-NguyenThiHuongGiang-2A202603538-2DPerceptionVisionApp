"""Fine-tune YOLO11n-cls (pretrained ImageNet) trên data/fruit (train/val, nguồn A).

  python src/train.py                 # GPU (Colab/Kaggle) ~10 phút
  python src/train.py --fraction 0.3  # CPU: dùng 30% ảnh train cho nhanh

Chép log sang docs/train-log.csv và checkpoint tốt nhất (theo val) sang models/final.pt.
Tập test (data/fruit_test) KHÔNG được dùng ở đây.
"""
from __future__ import annotations

import argparse
import shutil

from ultralytics import YOLO

from common import ROOT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n-cls.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--device", default=None, help="vd: 0 (GPU) hoặc cpu")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(ROOT / "data" / "fruit"),
        epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, fraction=args.fraction,
        device=args.device, seed=42, deterministic=True, patience=5,
        project=str(ROOT / "runs"), name="fruit", exist_ok=True,
    )
    run = ROOT / "runs" / "fruit"
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "docs").mkdir(exist_ok=True)
    shutil.copy2(run / "weights" / "best.pt", ROOT / "models" / "final.pt")
    shutil.copy2(run / "results.csv", ROOT / "docs" / "train-log.csv")
    (ROOT / "docs" / "train-args.txt").write_text(
        f"model={args.model} epochs={args.epochs} imgsz={args.imgsz} batch={args.batch} "
        f"fraction={args.fraction} seed=42\n", encoding="utf-8")
    print("Đã lưu models/final.pt và docs/train-log.csv")


if __name__ == "__main__":
    main()
