"""Hàm dùng chung: đọc nhãn từ tên thư mục, dự đoán xác suất "rotten"."""
from __future__ import annotations

import sys
from pathlib import Path

try:  # console Windows (cp1252) không in được tiếng Việt
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

ROOT = Path(__file__).resolve().parents[1]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FRUITS = ("apple", "banana", "orange")
CLASSES = ("fresh", "rotten")
MODEL_PATH = ROOT / "models" / "final.pt"
THRESHOLD_PATH = ROOT / "models" / "threshold.txt"


def parse_label(path: Path, root: Path) -> tuple[str, str] | None:
    """Đọc (loại quả, nhãn) từ tên các thư mục cha, ví dụ
    'rottenapples/' (nguồn A) hoặc 'stale_apple/' (nguồn B).
    'stale' được gộp vào 'rotten'. Trả None nếu không phải táo/chuối/cam.
    Đọc từ thư mục gần ảnh nhất ra ngoài, để thư mục cha kiểu 'Fresh and Stale/'
    không làm sai nhãn."""
    fruit = label = None
    for part in reversed([p.lower() for p in path.relative_to(root).parts[:-1]]):
        if fruit is None:
            fruit = next((f for f in FRUITS if f in part), None)
        if label is None:
            if "rotten" in part or "stale" in part:
                label = "rotten"
            elif "fresh" in part:
                label = "fresh"
    return (fruit, label) if fruit and label else None


def list_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT and p.is_file())


def load_threshold(default: float = 0.5) -> float:
    if THRESHOLD_PATH.exists():
        return float(THRESHOLD_PATH.read_text().strip())
    return default


def rotten_probs(model, paths: list[Path | str], batch: int = 64) -> list[float]:
    """Xác suất lớp 'rotten' cho từng ảnh."""
    idx = {v: k for k, v in model.names.items()}["rotten"]
    out: list[float] = []
    for i in range(0, len(paths), batch):
        chunk = [str(p) for p in paths[i:i + batch]]
        for r in model.predict(chunk, imgsz=224, verbose=False):
            out.append(float(r.probs.data[idx]))
    return out
