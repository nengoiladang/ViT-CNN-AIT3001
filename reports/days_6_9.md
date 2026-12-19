# Giai đoạn 3 · Ngày 6–9

ViT tự cài đặt đã học thuộc tập rất nhỏ và hoàn tất lượt chạy CIFAR-10 10%. ViT và ResNet dùng cùng mã tải dữ liệu, huấn luyện và đánh giá. Báo cáo này đối chiếu kết quả giai đoạn 3 và mục 4 của [kế hoạch](../PLAN.md).

## Cấu hình và số tham số thực tế

| Mô hình | Kiến trúc | Tham số trainable | Optimizer dùng cho lượt thử |
|---|---|---:|---|
| ViT | Ảnh RGB 32×32, patch 4×4, embedding 64, 4 tầng, 4 attention heads, MLP 256, dropout 0,1 | 208.074 | AdamW, learning rate 0,001, weight decay 0,05 |
| ResNet-20 | Ba stage, độ rộng 14/28/56, shortcut Option A | 206.776 | SGD, learning rate 0,05, momentum 0,9, weight decay 0,0001 |

Chênh lệch là 1.298 tham số, tương đương **0,62%** khi lấy ViT làm mẫu số. Hai mô hình khởi tạo trọng số từ đầu. ViT tự tính multi-head self-attention từ Q/K/V, dùng positional embedding học được, token `[CLS]`, MLP, residual và LayerNorm. Lượt chạy dùng đúng hai cấu hình đã lưu. [Cấu hình ViT](../configs/vit_pilot.json), [cấu hình ResNet](../configs/resnet_pilot.json), [vòng lặp dùng chung](../scripts/train.py).

## Kiểm tra ViT trên 20 ảnh

Chọn 2 ảnh mỗi lớp từ tập train 10% đã lưu cho seed 0. Dùng chuẩn hóa cố định để kiểm tra khả năng học thuộc. Accuracy trên 20 ảnh tăng từ **10% lên 100%** sau **80 bước**, loss giảm từ **2,3181 xuống 0,08335**. Bước backward đầu tiên cho gradient hữu hạn ở cả 56 tensor tham số. Một lượt chạy lại tái lập đúng ID ảnh và lịch sử loss/accuracy. [Mã kiểm tra](../scripts/check_vit.py), [log và ID ảnh](../runs/vit-tiny-train-seed0/summary.json).

Với 2 ảnh 32×32, mỗi ảnh tạo 64 patch token và 1 token `[CLS]`. Bốn tầng trả attention có kích thước `[2, 4, 65, 65]`. Trọng số hữu hạn, không âm, tổng theo chiều key bằng 1. Chế độ trả attention giữ nguyên logits ở chế độ đánh giá.

## Chạy thử trên 10% CIFAR-10

Cả hai lượt có **4.500 ảnh train**, **5.000 ảnh validation**, batch size **64**, seed lấy mẫu và huấn luyện **0**, và **3 epoch**. Mã dùng chung áp dụng cùng chính sách random crop và horizontal flip cho train, chuẩn hóa giống nhau và tính cross-entropy cùng top-1 accuracy. Mỗi mô hình thực hiện **213 bước cập nhật**.

| Mô hình | Train loss từ epoch 1 đến 3 | Validation loss từ epoch 1 đến 3 | Validation accuracy tốt nhất | Thời gian train | Thời gian cả vòng lặp |
|---|---|---|---:|---:|---:|
| ViT | 2,1158 → 1,9771 | 2,0647 → 1,9886 | 25,56% (epoch 3) | 25,37 s | 30,95 s |
| ResNet-20 | 2,1703 → 1,7617 | 1,9877 → 1,7092 | 35,28% (epoch 3) | 23,14 s | 30,71 s |

Lượt thử dùng Python 3.13.7 và PyTorch 2.14.0+cpu, 4 luồng mỗi tiến trình. Hai lượt có thời gian chạy chồng nhau, nên các số đo chỉ mô tả lượt thử này. Đã nạp lại checkpoint tốt nhất của cả hai và xác nhận validation loss, accuracy khớp log. Test chính thức không tham gia huấn luyện hay chọn checkpoint. [Log ViT](../runs/stage3-vit-10pct-seed0/metrics.csv), [checkpoint ViT](../runs/stage3-vit-10pct-seed0/best.pt), [log ResNet](../runs/stage3-resnet-10pct-seed0/metrics.csv), [checkpoint ResNet](../runs/stage3-resnet-10pct-seed0/best.pt).

## Đối chiếu nguyên tắc thiết kế

| Nguyên tắc trong mục 4 | Trạng thái và bằng chứng |
|---|---|
| Tách validation trước, tính tỷ lệ trên phần train còn lại | Đạt. Validation cố định 5.000 ảnh với seed 42. Tập train còn 45.000 ảnh. Các mức 10%/50%/100% có 4.500/22.500/45.000 ảnh. |
| Tập con lồng nhau, cân bằng lớp, dùng chung theo seed | Đạt. Tái tạo cả 11 mảng chỉ số từ nhãn thật cho kết quả trùng với các mảng đã lưu. Mỗi seed 0/1/2 có 450/2.250/4.500 ảnh mỗi lớp ở ba mức. Hai lượt 10% dùng cùng SHA-256 cho train và validation. |
| Lưu seed, mẫu, cấu hình, log, checkpoint | Đạt ở lượt thử. Manifest và các mảng lưu danh sách mẫu. Mỗi lượt lưu cấu hình hiệu lực, thông tin môi trường, hash của tập chia, metrics và checkpoint tốt nhất/cuối. Cả 25 kiểm thử dữ liệu đều qua. |
| Huấn luyện từ đầu và tham số gần nhau | Đạt ở lượt thử. Hai mô hình khởi tạo mới. Chênh lệch 0,62% thấp hơn mục tiêu khoảng 10%. |
| Dùng cùng tiền xử lý, augmentation, batch size và số epoch | Đạt ở lượt thử. Hai lượt dùng chung `CifarDataModule` và hàm đánh giá, batch size 64 và 3 epoch. Seed và chính sách augmentation được lưu. |
| Ghi số bước cập nhật và thời gian | Đạt. Mỗi lượt ghi bước lũy kế và thời gian train/validation theo epoch. |
| Giữ test độc lập và dùng validation để chọn cấu hình, checkpoint | Đạt ở lượt thử. Vòng lặp chỉ lấy train và validation, chọn checkpoint theo validation accuracy. |
| Tinh chỉnh với ngân sách tương đương và chốt cấu hình chính | Chưa thực hiện. Hai optimizer và siêu tham số là thiết lập thử ban đầu. Giai đoạn 4 sẽ so sánh các ứng viên theo cùng ngân sách trên validation rồi chốt cấu hình trước loạt chính. |
| Báo cáo mean ± std qua 3 seed, phân tích đường cong và lỗi | Chưa thực hiện loạt 18 lượt. Log thử đã có loss và accuracy train/validation theo epoch. Đường cong của loạt chính, confusion matrix và phân tích lỗi thuộc các giai đoạn sau. |
| Diễn giải trong phạm vi dữ liệu và ngân sách đã thử | Kết quả ở trên mô tả một seed, một tỷ lệ dữ liệu, ba epoch và hai cấu hình optimizer ban đầu. Cần loạt chính để kết luận ảnh hưởng của lượng dữ liệu. |

[Manifest chia dữ liệu](../data/indices/manifest.json), [số lượng theo lớp](split_counts.csv), [kiểm tra tập chia](split_validation.json), [cách chạy thử từng mô hình](../README.md#chạy-thử-từng-mô-hình).
