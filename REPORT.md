# FreshCheck · Kiểm tra trái cây tươi / hỏng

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
| License | chưa xác nhận được trên trang Kaggle; trích dẫn: Kalluri (2020) | trang Mendeley không ghi rõ; bài báo đi kèm theo CC BY 4.0. Trích dẫn: Meshram & Patil, *Data in Brief* 40 (2022), DOI 10.1016/j.dib.2021.107686 |
| Số ảnh dùng | train 11 556 · val 2 043 (`docs/data-summary.txt`) | test 300 (50 × 3 quả × 2 nhãn) |

**Phần mình tự làm** (`src/prepare_data.py`, danh sách từng ảnh trong `docs/data-manifest.csv`):
1. Gộp nhãn thành 2 lớp: `fresh` (A: fresh, B: Good) và `rotten` (A: rotten, B: Bad). Bỏ 3 loại quả và nhóm Mixed của nguồn B.
2. Bỏ ảnh trùng y hệt (MD5) trong mỗi nguồn. **Kiểm tra độc lập A–B** theo hash và tên ảnh gốc, script tự dừng nếu trùng quá 5% (kết quả: 0 trùng hash, 0 trùng tên).
3. **Chia theo nguồn:** toàn bộ nguồn A dùng cho train/val (85/15, phân tầng theo quả × nhãn, seed 42), chia **theo ảnh gốc**: mọi bản `rotated_by_*`, `vertical_flip_*`, `saltandpepper_*`… của một ảnh nằm chung một tập (1 511 ảnh gốc / 13 599 ảnh). Test lấy hoàn
   toàn từ nguồn B, mỗi (quả, nhãn) 50 ảnh. Model chưa từng thấy máy ảnh, nền và cách chụp của nguồn B, nên con số
   test phản ánh tình huống dùng thật tốt hơn so với chia ngẫu nhiên trong một dataset.
4. **Rà nhãn test:** xem từng ảnh trên lưới (`data/review/*.jpg`) trước khi đo. Bản chạy này giữ đủ 300 ảnh test, không xoá ảnh nào. Sau khi đo mới thấy 2 ảnh có nhãn đáng ngờ (ảnh 26 và 66, xem mục 4), nghĩa là lần rà này chưa đủ kỹ.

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
- **Nơi train:** Google Colab GPU, 10 epoch mất khoảng 21 phút (cột `time` trong log). Notebook: `notebooks/train_colab.ipynb`.
- **Log:** `docs/train-log.csv`, tham số: `docs/train-args.txt`. Checkpoint tốt nhất theo val: `models/final.pt`.
- **Ngưỡng:** báo "hỏng" khi P(rotten) ≥ t. Chọn trên **val** (`src/choose_threshold.py`): lấy t có precision cao nhất
  trong các ngưỡng giữ recall(rotten) ≥ 0.95 → **t = 0.5**: mọi ngưỡng từ 0.50 đến 0.90 đều cho precision 1.00 và recall ≥ 0.98 trên val, nên chọn ngưỡng gần 0.5 nhất (`models/threshold.txt`, cả đường cong ở `docs/val-threshold.csv`).
  Val đạt accuracy 0.995 ở epoch cuối. Con số này cao vì val cùng nguồn với train, không phản ánh chất lượng thật (xem mục 4).

## 4. Đo trung thực

Đo **một lần** trên test nguồn B, sau khi đã chốt model và ngưỡng trên val (`src/evaluate.py`).

Kết quả test: Recall(rotten) = 0.967

Precision(rotten) = 0.704 · Accuracy = 0.780 · số ảnh test = 300 · ngưỡng t = 0.5.

| | đoán tươi | đoán hỏng |
|---|---:|---:|
| thật tươi | 89 | **61** (FP) |
| thật hỏng | **5** (FN) | 145 |

Theo loại quả: táo accuracy 0.72, chuối 0.84, cam 0.78. **So với mục tiêu:** recall 0.967 ≥ 0.90 là **đạt**;
precision 0.704 < 0.80 là **chưa đạt**: cứ khoảng 10 quả bị báo hỏng thì 3 quả thật ra còn tươi.
Khoảng cách giữa val (0.995) và test (0.780) cho thấy model học cả đặc điểm của nguồn A (nền, cách chụp) chứ không chỉ học dấu hiệu hỏng.
Log: `docs/test-metrics.txt`, dự đoán từng ảnh: `docs/test-predictions.csv`. Kết quả theo từng loại quả có trong log.

**Phân tích lỗi** (66 lỗi, toàn bộ ảnh trong `docs/errors/`, sắp xếp từ lỗi tự tin nhất). Lỗi lệch hẳn về một phía:
61 quả tươi bị báo hỏng, chỉ 5 quả hỏng bị bỏ sót. 30/61 lỗi FP có P(hỏng) ≥ 0.95, tức model sai mà rất tự tin.

| # | Ảnh | Thật → Đoán | Vì sao sai (giả thuyết) |
|---|---|---|---|
| 1 | ![](docs/errors/03_banana_that-fresh_doan-rotten_p1.00.jpg) | tươi → hỏng (P = 1.00) | **Nền lạ.** Chuối tươi nằm trên cỏ. Nguồn A gần như chỉ có nền trơn, nên model coi nền nhiều chi tiết (cỏ, vải hoa văn, gỗ, khung cửa: ảnh 01, 04, 09, 10, 12) là dấu hiệu "hỏng". Đây là nhóm lỗi lớn nhất. |
| 2 | ![](docs/errors/49_banana_that-fresh_doan-rotten_p0.85.jpg) | tươi → hỏng (P = 0.85) | **Chín ≠ hỏng.** Chuối chín có đốm nâu tự nhiên, FruitNet gán Good, nhưng đốm nâu giống vết thâm của chuối hỏng trong nguồn A (ảnh 39, 55, 61, 63, 65 cũng vậy). Ranh giới nhãn giữa 2 nguồn khác nhau. |
| 3 | ![](docs/errors/05_orange_that-fresh_doan-rotten_p1.00.jpg) | tươi → hỏng (P = 1.00) | **Giống quả khác.** Cam Ấn Độ vỏ sần, loang xanh vàng, khác cam vỏ cam đều màu trong nguồn A. Vỏ loang bị hiểu là mốc hoặc héo (ảnh 06, 37, 43, 57). |
| 4 | ![](docs/errors/29_apple_that-rotten_doan-fresh_p0.01.jpg) | hỏng → tươi (P = 0.01) | **Nhiều quả, chụp xa.** Ba quả táo nhỏ trong khung, vết hỏng chỉ còn vài pixel ở 224 px. Ảnh 30 và 33 cùng kiểu. Ảnh nhiều quả cũng nằm ngoài giả định "mỗi ảnh một quả" của app. |
| 5 | ![](docs/errors/66_orange_that-rotten_doan-fresh_p0.41.jpg) | hỏng → tươi (P = 0.41) | **Nhãn có thể sai.** Trong ảnh lẫn quả trông giống xoài, không chỉ cam. Ảnh 26 trông cũng gần như tươi. Hai ảnh này lẽ ra nên bị loại khi rà nhãn test. Mình không sửa nhãn sau khi đo, để con số giữ nguyên như lượt đo duy nhất. |

**Vùng "Không chắc" của app** (|P − 0.5| < 0.15) chỉ bắt được 4/66 lỗi (16/300 ảnh rơi vào vùng này), vì phần lớn lỗi có P gần 0 hoặc 1.
Ngoài vùng này accuracy vẫn chỉ 0.78, nên ở nguồn ảnh mới, mức tự tin của model không đáng tin.

**Giới hạn của phép đo:** test chỉ có 300 ảnh từ một nguồn (FruitNet), gồm 3 loại quả, nên khoảng tin cậy rộng (± khoảng 0.05 cho accuracy).
Một số ảnh có nhiều quả, trong khi app giả định mỗi ảnh một quả. FruitNet có thể chụp cùng một quả nhiều lần, nên các ảnh test không hoàn toàn độc lập
với nhau. Ranh giới "chín / chớm hỏng / hỏng" của FruitNet và nguồn A khác nhau, nên một phần lỗi FP là do định nghĩa nhãn chứ không chỉ do model.

## 5. App

`src/app.py` (Gradio): người dùng tải lên nhiều ảnh, mỗi ảnh một quả. App dùng P(rotten) của model và ngưỡng t đã chọn trên val để:
- gán **TƯƠI / HỎNG**, hoặc **KHÔNG CHẮC** khi |P(rotten) − t| < 0.15, để người dùng tự kiểm lại thay vì app đoán bừa;
- **đếm** số quả tươi, hỏng, không chắc, và liệt kê số thứ tự các quả cần loại bỏ;
- **cảnh báo** cả lô khi hơn 30% số quả bị hỏng.

Demo: docs/demo/demo-ket-qua.png

Ảnh demo ghép từ đầu ra thật của hàm `check()` trong `src/app.py`, chạy trên CPU với 6 ảnh ngoài lấy từ Wikimedia Commons
(không thuộc train, val hay test). Kết quả: 3 tươi, 3 hỏng, cả 6 ảnh đúng, app đề nghị loại bỏ #2, #4, #6 và bật cảnh báo lô hàng.
Đây chỉ là minh hoạ, không phải phép đo: 6 ảnh nền sạch, giống kiểu ảnh của nguồn A. Ảnh #6 có nhiều quả, nằm ngoài giả định "mỗi ảnh một quả".
Nguồn ảnh: Abhijit Tembhekar (CC BY 2.0), Shams948 (CC0), Evan-Amos (CC BY-SA 3.0), TwoWings (Public domain),
Ivar Leidus (CC BY-SA 4.0), Wormsandstuff (CC0).

## 6. Thử nghiệm thêm (tuỳ chọn)

Chưa làm thử nghiệm cải tiến có so sánh. Lần chạy 1 (bị rò rỉ, test 1.00) và lần chạy 2 (test 0.78) **không phải** một thí nghiệm so sánh,
vì tập test khác nhau. Lần 1 chỉ được giữ lại để ghi nhận lỗi rò rỉ (`docs/run1-leaky/`).

## 7. Hạn chế và bước tiếp

- Chỉ hỗ trợ táo, chuối, cam, mỗi ảnh một quả. Ảnh nhiều quả hoặc loại quả khác sẽ cho kết quả vô nghĩa, vì app chưa kiểm tra đầu vào.
- **Đã thấy trên test:** nền lạ (cỏ, vải, gỗ) khiến model báo hỏng nhầm. Ở sạp chợ thật, nền còn lộn xộn hơn, nên precision có thể thấp hơn 0.70.
- Chưa phân biệt được "chín" (chuối có đốm) với "hỏng", và chưa quen giống cam vỏ xanh loang.
- Model sai mà vẫn rất tự tin, nên vùng "Không chắc" gần như không giúp được khi gặp ảnh khác nguồn.
- **Nếu có thêm một tuần:** thêm dữ liệu train có nền đa dạng (một dataset thứ ba, hoặc cắt quả rồi dán lên nền ngẫu nhiên),
  định nghĩa lại nhãn chín/hỏng cho thống nhất, chọn ngưỡng trên một val khác nguồn với train để val giống điều kiện thật hơn,
  tự chụp khoảng 300 ảnh ở chợ để làm test thật, và thêm bước detection để xử lý ảnh nhiều quả.

## 8. Cách chạy lại

Train trên Colab hoặc Kaggle: mở `notebooks/train_colab.ipynb`, bật GPU rồi chạy lần lượt (ô 1 clone repo, ô 2 tải dữ liệu). Hoặc chạy bằng lệnh từ gốc repo:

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

Chỉ chạy app (đã có sẵn `models/final.pt` và `models/threshold.txt` trong repo, không cần dữ liệu, chạy được trên CPU):

```sh
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python src/app.py        # mở http://127.0.0.1:7860
```

Trên Windows, nên tạo môi trường ở đường dẫn ngắn ngoài repo (xem README), ví dụ:

```powershell
python -m venv D:\venv18
D:\venv18\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
D:\venv18\Scripts\python.exe -m pip install -r requirements.txt
D:\venv18\Scripts\python.exe src\app.py
```
