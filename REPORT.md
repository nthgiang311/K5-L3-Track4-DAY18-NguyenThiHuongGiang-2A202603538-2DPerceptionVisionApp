# FreshCheck · Kiểm tra trái cây tươi / hỏng

> ⚠️ Bản nháp. Thay mọi chỗ `TODO` bằng số thật từ các file trong `docs/` sau khi chạy notebook, rồi xoá dòng này.

## 1. Ý tưởng

**Người dùng:** người đi chợ, chủ sạp trái cây nhỏ. **Tình huống:** khi nhập hàng hoặc chọn mua, họ chụp ảnh từng quả
táo, chuối, cam, và app báo quả nào **hỏng cần loại bỏ**, quả nào **không chắc cần xem lại bằng tay**, rồi đếm số quả
phải bỏ trong lô.

Bỏ sót một quả hỏng (lỗi FN) đắt hơn loại nhầm một quả tươi, vì quả hỏng làm hỏng lây các quả khác và gây mất khách.
**Chỉ số "dùng được":** Recall(rotten) ≥ 0.90 trên tập test lấy từ **nguồn khác** với dữ liệu train, đồng thời
Precision(rotten) ≥ 0.80 để không loại bỏ quá nhiều quả tươi.

## 2. Dữ liệu (data card)

Bài này **không tự chụp ảnh**. Phần mình tự làm là **tuyển chọn**: ghép 2 dataset công khai, gộp nhãn, chia theo nguồn,
lọc trùng và rà nhãn test.

| | Nguồn A: train / val | Nguồn B: test |
|---|---|---|
| Dataset | Kaggle `sriramr/fruits-fresh-and-rotten-for-classification` | **FruitNet** (Meshram & Patil, Data in Brief 2022), [Mendeley b6fftwbr2v](https://data.mendeley.com/datasets/b6fftwbr2v) |
| Đặc điểm | ảnh chụp màn hình quả trên nền đơn giản, kèm nhiều bản xoay/lật/nhiễu của cùng ảnh gốc | ảnh chụp thật ở Ấn Độ, nhiều nền và ánh sáng khác nhau, tác giả khác hẳn nguồn A |
| Lớp gốc | fresh/rotten × apple, banana, orange | Good/Bad/Mixed × 6 loại (chỉ lấy apple, banana, orange; bỏ Mixed) |
| License | TODO (xem mục License trên trang Kaggle) | TODO |
| Số ảnh dùng | train TODO · val TODO (`docs/data-summary.txt`) | test TODO (sau khi rà) |

**Phần mình tự làm** (`src/prepare_data.py`, danh sách từng ảnh trong `docs/data-manifest.csv`):
1. Gộp nhãn thành 2 lớp: `fresh` (A: fresh, B: Good) và `rotten` (A: rotten, B: Bad). Bỏ 3 loại quả và nhóm Mixed của nguồn B.
2. Bỏ ảnh trùng y hệt (MD5) trong mỗi nguồn. **Kiểm tra độc lập A–B** theo hash và tên ảnh gốc, script tự dừng nếu trùng quá 5% (kết quả: TODO trùng hash, TODO trùng tên).
3. **Chia theo nguồn:** toàn bộ nguồn A dùng cho train/val (85/15, phân tầng theo quả × nhãn, seed 42), chia **theo ảnh gốc**: mọi bản `rotated_by_*`, `vertical_flip_*`, `saltandpepper_*`… của một ảnh nằm chung một tập (TODO ảnh gốc / TODO ảnh). Test lấy hoàn
   toàn từ nguồn B, mỗi (quả, nhãn) 50 ảnh. Model chưa từng thấy máy ảnh, nền và cách chụp của nguồn B, nên con số
   test phản ánh tình huống dùng thật tốt hơn so với chia ngẫu nhiên trong một dataset.
4. **Rà nhãn test:** xem từng ảnh trên lưới (`data/review/*.jpg`), xoá TODO ảnh sai nhãn hoặc mơ hồ (ví dụ: TODO). Mất khoảng TODO phút.

Nhãn train/val giữ nguyên theo nguồn A, không rà lại từng ảnh. Val vẫn cùng buổi chụp với train nên dễ hơn test;
val chỉ dùng để chọn checkpoint và ngưỡng, không dùng để báo cáo chất lượng.

**Lần chạy 1 bị rò rỉ và đã bỏ** (`docs/run1-leaky/`): test ban đầu lấy từ Kaggle `raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables`,
hoá ra là bản đăng lại của nguồn A (300/300 ảnh test trùng hash với A, cùng tên file). Kết quả 1.00 của lần đó không được dùng. Riêng tư: ảnh chỉ có trái cây, không có người. Dữ liệu không đưa lên repo, xem cách tải ở mục 8.

## 3. Model và train

- **Bài toán:** phân loại ảnh 2 lớp (`fresh` / `rotten`).
- **Mô hình:** `yolo11n-cls.pt` của Ultralytics, pretrained trên ImageNet, fine-tune toàn bộ. Lý do: nhỏ (khoảng 1.6M tham
  số, vài MB) nên chạy nhanh trên CPU trong app, train trên GPU miễn phí chỉ mất vài phút, và ImageNet đã có sẵn các
  lớp táo, chuối, cam.
- **Cấu hình:** imgsz 224 (đủ để thấy vết thâm, mốc), 10 epoch, batch 64, patience 5, seed 42, augmentation mặc định của
  Ultralytics (lật, đổi màu HSV, RandAugment) để model bớt phụ thuộc vào nền và ánh sáng của nguồn A.
- **Nơi train:** TODO (Colab T4 / Kaggle P100), mất TODO phút. Notebook: `notebooks/train_colab.ipynb`.
- **Log:** `docs/train-log.csv`, tham số: `docs/train-args.txt`. Checkpoint tốt nhất theo val: `models/final.pt`.
- **Ngưỡng:** báo "hỏng" khi P(rotten) ≥ t. Chọn trên **val** (`src/choose_threshold.py`): lấy t có precision cao nhất
  trong các ngưỡng giữ recall(rotten) ≥ 0.95 → **t = TODO** (`models/threshold.txt`, cả đường cong ở `docs/val-threshold.csv`).

## 4. Đo trung thực

Đo **một lần** trên test nguồn B, sau khi đã chốt model và ngưỡng trên val (`src/evaluate.py`).

Kết quả test: Recall(rotten) = TODO

Precision(rotten) = TODO · Accuracy = TODO · số ảnh test = TODO · ngưỡng t = TODO.
Log: `docs/test-metrics.txt`, dự đoán từng ảnh: `docs/test-predictions.csv`. Kết quả theo từng loại quả có trong log.

**Phân tích lỗi** (ảnh trong `docs/errors/`, sắp xếp từ lỗi tự tin nhất):

| # | Ảnh | Thật → Đoán | Vì sao sai (giả thuyết) |
|---|---|---|---|
| 1 | ![](docs/errors/TODO.jpg) | TODO | TODO |
| 2 | ![](docs/errors/TODO.jpg) | TODO | TODO |
| 3 | ![](docs/errors/TODO.jpg) | TODO | TODO |

**Giới hạn của phép đo:** test chỉ có TODO ảnh từ một nguồn, gồm 3 loại quả. Mỗi ảnh chụp một quả, trong khi ngoài
đời có thể cả chùm hoặc cả rổ. FruitNet có thể chụp cùng một quả nhiều lần, nên các ảnh test không hoàn toàn độc lập với nhau. Ranh
giới giữa "chớm hỏng" và "hỏng" phụ thuộc người gán nhãn.

## 5. App

`src/app.py` (Gradio): người dùng tải lên nhiều ảnh, mỗi ảnh một quả. App dùng P(rotten) của model và ngưỡng t đã chọn trên val để:
- gán **TƯƠI / HỎNG**, hoặc **KHÔNG CHẮC** khi |P(rotten) − t| < 0.15, để người dùng tự kiểm lại thay vì app đoán bừa;
- **đếm** số quả tươi, hỏng, không chắc, và liệt kê số thứ tự các quả cần loại bỏ;
- **cảnh báo** cả lô khi hơn 30% số quả bị hỏng.

Demo: `docs/demo/` (TODO: ảnh chụp màn hình hoặc GIF app chạy với ảnh test).

## 6. Thử nghiệm thêm (tuỳ chọn)

TODO (tuỳ chọn): so sánh imgsz 224 với 320, hoặc fine-tune với zero-shot CLIP ("a photo of a fresh/rotten fruit"), chốt cấu hình trên val và đo trên cùng tập test.

## 7. Hạn chế và bước tiếp

- Chỉ hỗ trợ táo, chuối, cam, mỗi ảnh một quả. Ảnh nhiều quả hoặc loại quả khác sẽ cho kết quả vô nghĩa, vì app chưa kiểm tra đầu vào.
- Nguồn A chủ yếu chụp trên nền đơn giản, nên ảnh ở sạp chợ với nền lộn xộn hoặc ánh sáng vàng có thể làm model sai nhiều hơn.
- Chưa phân biệt được "chín muồi" (chuối có đốm) với "hỏng".
- **Nếu có thêm một tuần:** tự chụp khoảng 300 ảnh ở chợ để làm test thật, thêm bước detection để xử lý ảnh nhiều quả,
  thêm lớp "không phải trái cây", và đóng gói app lên điện thoại.

## 8. Cách chạy lại

Train trên Colab hoặc Kaggle: mở `notebooks/train_colab.ipynb`, bật GPU, sửa URL repo ở ô đầu rồi chạy lần lượt. Hoặc chạy bằng lệnh từ gốc repo:

```sh
pip install -r requirements.txt kagglehub
# Tải 2 dataset (in ra đường dẫn A và B)
python -c "import kagglehub as k; print(k.dataset_download('sriramr/fruits-fresh-and-rotten-for-classification'))"
# FruitNet: tải từ https://data.mendeley.com/datasets/b6fftwbr2v và giải nén (hoặc mirror Kaggle, xem notebook)
python src/prepare_data.py --src-a <đường dẫn A> --src-b <đường dẫn B> --test-per-class 50
python src/train.py --epochs 10            # thêm --device cpu --fraction 0.3 nếu không có GPU
python src/choose_threshold.py --min-recall 0.95
python src/evaluate.py
```

Chỉ chạy app (đã có sẵn `models/final.pt` và `models/threshold.txt` trong repo, không cần dữ liệu):

```sh
pip install -r requirements.txt
python src/app.py        # mở http://127.0.0.1:7860
```
