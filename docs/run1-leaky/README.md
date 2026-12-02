# Lần chạy 1: BỊ RÒ RỈ, không dùng làm kết quả

Test lấy từ Kaggle `raghavrpotdar/fresh-and-stale-images-of-fruits-and-vegetables`, tưởng là nguồn độc lập.
Thực tế đây là bản đăng lại của nguồn A (`sriramr/fruits-fresh-and-rotten-for-classification`):

- `data-summary.txt`: "bỏ 300 ảnh nguồn A trùng hash với test" → cả 300/300 ảnh test có bản y hệt trong nguồn A.
- Tên file giống nhau (`Screen Shot 2018-06-08 at 5.03.05 PM.png`), cùng tiền tố biến đổi (`rotated_by_75_`, `saltandpepper_`, `vertical_flip_`).
- Đã bỏ bản trùng y hệt, nhưng bản xoay/lật của cùng ảnh gốc vẫn ở trong train → test 1.00, val 1.00, xác suất toàn 0.0 hoặc 1.0.

Sửa ở lần 2: test đổi sang FruitNet (tác giả và ảnh khác hẳn); `prepare_data.py` tự DỪNG nếu hai nguồn trùng >5%;
train/val trong nguồn A chia theo ảnh gốc (mọi bản biến đổi của một ảnh nằm chung một split).
