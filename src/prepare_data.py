"""Tuyển chọn và chia dữ liệu THEO NGUỒN.

Nguồn A (Kaggle sriramr/fruits-fresh-and-rotten-for-classification)  -> train / val
Nguồn B (FruitNet, Meshram & Patil 2022, Mendeley b6fftwbr2v: Good/Bad Quality) -> test

Train/val chia THEO ẢNH GỐC: mọi bản xoay/lật/nhiễu của một ảnh nằm chung một tập.

  python src/prepare_data.py --src-a <thư mục A> --src-b <thư mục B>

Đầu ra:
  data/fruit/train/{fresh,rotten}/   data/fruit/val/{fresh,rotten}/
  data/fruit_test/{fresh,rotten}/    (để riêng, không đưa vào lệnh train)
  data/review/*.jpg                  (lưới ảnh test để rà nhãn bằng mắt)
  docs/data-manifest.csv, docs/data-summary.txt
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from common import CLASSES, FRUITS, ROOT, group_key, list_images, parse_label


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def collect(src: Path, source: str) -> list[dict]:
    rows, seen = [], set()
    for p in list_images(src):
        lab = parse_label(p, src)
        if lab is None:
            continue
        h = md5(p)
        if h in seen:  # bỏ ảnh trùng y hệt trong cùng nguồn
            continue
        seen.add(h)
        rows.append({"src": p, "source": source, "fruit": lab[0], "label": lab[1], "md5": h,
                     "group": f"{lab[0]}|{lab[1]}|{group_key(p)}"})
    return rows


def review_sheet(paths: list[Path], title: str, out: Path, cols: int = 10, cell: int = 120) -> None:
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * cell + 24), "white")
    d = ImageDraw.Draw(sheet)
    d.text((4, 4), title, fill="black")
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        im.thumbnail((cell - 4, cell - 18))
        x, y = (i % cols) * cell, (i // cols) * cell + 24
        sheet.paste(im, (x + 2, y + 2))
        d.text((x + 2, y + cell - 15), p.stem[-14:], fill="red")
    sheet.save(out, quality=85)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-a", type=Path, required=True)
    ap.add_argument("--src-b", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-per-class", type=int, default=50,
                    help="số ảnh test mỗi (quả, nhãn); nhỏ để rà tay được từng ảnh")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    a, b = collect(args.src_a, "A"), collect(args.src_b, "B")
    if not a or not b:
        raise SystemExit(f"Không đọc được ảnh: nguồn A {len(a)} ảnh, nguồn B {len(b)} ảnh. Kiểm tra đường dẫn.")

    # Kiểm tra 2 nguồn có thật sự độc lập không
    same_hash = len({r["md5"] for r in a} & {r["md5"] for r in b})
    same_name = len({r["group"] for r in a} & {r["group"] for r in b})
    print(f"Kiểm tra độc lập: {same_hash} ảnh trùng hash, {same_name} ảnh gốc trùng tên giữa A và B")
    if same_hash > 0.05 * len(b) or same_name > 0.05 * len(b):
        raise SystemExit("DỪNG: nguồn B trùng nhiều với nguồn A -> không dùng làm test độc lập được.")

    # Test: lấy mẫu cân bằng từ nguồn B
    groups = defaultdict(list)
    for r in b:
        groups[(r["fruit"], r["label"])].append(r)
    test = []
    for key in sorted(groups):
        rng.shuffle(groups[key])
        test += groups[key][: args.test_per_class]
    for r in test:
        r["split"] = "test"

    # Train/val: nguồn A, bỏ ảnh trùng hash với test (chống rò rỉ chéo nguồn)
    test_hash = {r["md5"] for r in test}
    leaked = [r for r in a if r["md5"] in test_hash]
    a = [r for r in a if r["md5"] not in test_hash]
    # chia theo ảnh gốc (group), phân tầng theo (quả, nhãn)
    by_group = defaultdict(list)
    for r in a:
        by_group[r["group"]].append(r)
    strata = defaultdict(list)
    for g in sorted(by_group):
        strata[g.rsplit("|", 1)[0]].append(g)
    for key in sorted(strata):
        gs = strata[key]
        rng.shuffle(gs)
        n_val = round(len(gs) * args.val_frac)
        for i, g in enumerate(gs):
            for r in by_group[g]:
                r["split"] = "val" if i < n_val else "train"

    # Ghi ảnh
    for d in ("fruit", "fruit_test", "review"):
        shutil.rmtree(args.out / d, ignore_errors=True)
    rows = a + test
    for r in rows:
        base = args.out / "fruit_test" if r["split"] == "test" else args.out / "fruit" / r["split"]
        dst = base / r["label"] / f'{r["source"]}_{r["fruit"]}_{r["md5"][:12]}{r["src"].suffix.lower()}'
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r["src"], dst)
        r["dst"] = dst

    # Lưới ảnh test để rà nhãn
    (args.out / "review").mkdir(parents=True, exist_ok=True)
    for fruit in FRUITS:
        for label in CLASSES:
            ps = [r["dst"] for r in test if r["fruit"] == fruit and r["label"] == label]
            if ps:
                review_sheet(ps, f"TEST {fruit} / {label} ({len(ps)} anh)", args.out / "review" / f"{fruit}_{label}.jpg")

    # Manifest + tóm tắt
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    with open(docs / "data-manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "source", "fruit", "label", "md5", "original", "file"])
        for r in rows:
            w.writerow([r["split"], r["source"], r["fruit"], r["label"], r["md5"],
                        r["src"].relative_to(args.src_a if r["source"] == "A" else args.src_b).as_posix(),
                        r["dst"].relative_to(ROOT).as_posix() if r["dst"].is_relative_to(ROOT) else r["dst"].as_posix()])
    c = Counter((r["split"], r["fruit"], r["label"]) for r in rows)
    lines = [f"seed={args.seed} val_frac={args.val_frac} test_per_class={args.test_per_class}",
             f"nguồn A: {len(by_group)} ảnh gốc / {len(a)} ảnh (gồm bản biến đổi); chia train/val theo ảnh gốc",
             f"kiểm tra độc lập A-B: {same_hash} trùng hash, {same_name} trùng tên ảnh gốc",
             f"bỏ {len(leaked)} ảnh nguồn A trùng hash với test", "split,fruit,label,count"]
    lines += [f"{s},{fr},{lb},{n}" for (s, fr, lb), n in sorted(c.items())]
    lines += [f"TOTAL {s}: {sum(n for (ss, _, _), n in c.items() if ss == s)}" for s in ("train", "val", "test")]
    (docs / "data-summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nRà nhãn test: mở các ảnh trong {args.out / 'review'}; xoá ảnh sai nhãn trong {args.out / 'fruit_test'}"
          " rồi ghi số ảnh đã xoá vào REPORT mục 2.")


if __name__ == "__main__":
    main()
