# Demo phân loại ảnh CIFAR-10

Demo chạy trên CPU tại `127.0.0.1`. Chương trình dùng hai checkpoint tốt nhất theo validation trong thí nghiệm 6 epoch. Để trình diễn ở máy khác, giải nén toàn bộ gói demo và giữ nguyên cấu trúc thư mục.

## Khởi động

Trên Windows đã cài các thư viện của project, nhấp đúp **`run_demo.cmd`** ở thư mục gốc. Trình duyệt sẽ mở ở một cổng trống. Có thể dùng lệnh sau từ thư mục chứa `scripts/` với Python đã cài các thư viện.

```powershell
python -m scripts.demo --open
```

Nếu cần chuẩn bị môi trường trên một máy Windows mới, chạy các lệnh sau bằng PowerShell, với Python 3.13.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.demo --port 0 --open
```

Lệnh không có `--open` sẽ in URL để mở thủ công. Cổng mặc định là 8765. Dùng `--port 0` để chọn cổng trống. Nhấn **Ctrl+C** trong cửa sổ lệnh khi trình diễn xong. Sau khi cài thư viện và có checkpoint, demo hoạt động ngoại tuyến, không cần tải bộ CIFAR-10 đầy đủ.

## Trình diễn

1. Dùng cấu hình mặc định **100% dữ liệu, seed 0** và ảnh mèo số 00061. ViT dự đoán mèo khoảng 37,21%, ResNet-20 dự đoán chó khoảng 93,42%. Đổi sang ảnh ngựa số 00020 để xem cả hai mô hình nhận đúng. Sáu ảnh mẫu lưu nguyên pixel từ các ví dụ kiểm thử ở giai đoạn 5. Nhãn dưới ảnh mẫu là nhãn thật.
2. Chọn **Dữ liệu huấn luyện** và **Seed** để đổi cùng lúc hai checkpoint của cùng một cặp. Mỗi mô hình có thể chọn epoch khác nhau. Bảng xác suất liệt kê đủ 10 lớp, xếp theo xác suất lớn hơn giữa hai mô hình ở từng lớp. Các số hiển thị được làm tròn.
3. Chuyển giữa **Rollout** và **CLS tầng cuối**. Thanh độ phủ thay đổi độ trong suốt. Mỗi lưới gồm 8 × 8 ô, mỗi ô ứng với 4 × 4 pixel. Trọng số của 64 ô có tổng 1. Thang màu chạy từ 0 đến cực đại riêng của bản đồ đang xem. Màu nóng thể hiện trọng số lớn trong ảnh đó, không chứng minh quan hệ nhân quả với dự đoán.
4. Dùng **Chọn ảnh** hoặc kéo thả PNG, JPEG hay WebP, tối đa 10 MiB và 24 triệu pixel. Ảnh được xoay theo EXIF, ghép nền trắng nếu có vùng trong suốt, chuyển RGB, co giãn toàn ảnh về 32 × 32 và chuẩn hóa theo cấu hình huấn luyện. Nên chọn ảnh gần vuông, vật thể rõ. Hai mô hình luôn chọn một trong 10 lớp dù ảnh thuộc loại khác.
5. **Tải JSON** xuất tỷ lệ dữ liệu, seed, tên 10 lớp theo thứ tự huấn luyện, nhãn dự đoán, epoch, xác suất của cả hai mạng, hai ma trận attention và ảnh RGB 32 × 32 dưới dạng PNG base64. Trình duyệt chỉ gửi ảnh cho máy chủ cục bộ. Máy chủ không ghi ảnh tải lên ra đĩa.

## Khi dùng mã nguồn từ Git

Git bỏ qua `runs/` và `*.pt`. Giải nén gói Kaggle `stage4-results.zip` vào `runs/` hoặc chỉ định `--run-dir` trỏ tới thư mục chứa `main/`. Mỗi cặp cần có cả hai thư mục, ví dụ như sau.

```text
runs/stage4-kaggle/main/
  vit-p100-s0/       best.pt, run_config.json, summary.json
  resnet-p100-s0/    best.pt, run_config.json, summary.json
```

Giao diện tự liệt kê các cặp có đủ tệp. Phiên bản đầy đủ có 9 cặp từ các mức 10%, 50%, 100% và seed 0, 1, 2. Chỉ dùng checkpoint có nguồn gốc tin cậy. Đối chứng 30 epoch dùng validation riêng và không nằm trong demo.
