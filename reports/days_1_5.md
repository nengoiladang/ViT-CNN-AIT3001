# Kết quả ngày 1–5

## Câu hỏi nghiên cứu và tài liệu

Khi huấn luyện từ đầu trên các tập CIFAR-10 10%, 50% và 100% giống nhau, ViT và ResNet thay đổi độ chính xác ra sao nếu số tham số gần bằng nhau? Giả thuyết cần kiểm tra là tích chập khai thác quan hệ không gian cục bộ tốt hơn khi có ít dữ liệu, còn chênh lệch giữa hai kiến trúc thay đổi khi tăng dữ liệu.

- **ViT.** Ảnh được tách thành patch, chiếu thành token và cộng embedding vị trí. Self-attention cho phép các token tương tác trên toàn ảnh. Ở thí nghiệm tiền huấn luyện của bài báo, ViT nhạy với lượng dữ liệu hơn ResNet khi tập tiền huấn luyện nhỏ. Thiết lập CIFAR-10 huấn luyện từ đầu của project dùng để kiểm tra câu hỏi này ở quy mô khác. [Dosovitskiy và cộng sự, mục 3.1 và 4.3](https://arxiv.org/html/2010.11929).
- **ResNet.** Shortcut truyền đầu vào tới đầu ra của khối để các lớp học phần dư. Biến thể CIFAR dùng ảnh 32×32, ba stage có độ phân giải 32, 16 và 8, shortcut Option A và global average pooling. Đây là cấu trúc dùng cho baseline trong project. [He và cộng sự, mục 4.2](https://arxiv.org/pdf/1512.03385).
- **DeiT.** Bài báo cho thấy cách huấn luyện và augmentation giúp Transformer học hiệu quả trên ImageNet. Biến thể distillation dùng thêm token để học dự đoán từ mô hình teacher. Đây là tài liệu cho phần mở rộng sau thí nghiệm chính. [Touvron và cộng sự, mục 4 và 5](https://proceedings.mlr.press/v139/touvron21a/touvron21a.pdf).

## Dữ liệu và môi trường

Đã tải bản sao nguyên vẹn của CIFAR-10 Python từ MIT Open Learning và đối chiếu MD5 `c58f30108f718f92721af3b95e74349a` với nguồn gốc. Các mẫu là ảnh RGB 32×32 thuộc 10 lớp. [CIFAR-10, Đại học Toronto](https://cave.cs.toronto.edu/kriz/cifar.html), [bản sao MIT Open Learning](https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python).

| Tập | Số ảnh | Số ảnh mỗi lớp |
|---|---:|---:|
| Validation cố định | 5.000 | 500 |
| Train 10% | 4.500 | 450 |
| Train 50% | 22.500 | 2.250 |
| Train 100% | 45.000 | 4.500 |
| Test chính thức | 10.000 | 1.000 |

Seed chia validation là **42**. Với mỗi seed lấy mẫu **0, 1 và 2**, tập 10% nằm trong tập 50%, tập 50% nằm trong tập 100%. Kiểm tra trên nhãn thật xác nhận các tập cân bằng lớp, không trùng validation và khớp SHA-256 với chỉ số đã lưu. [Manifest](../data/indices/manifest.json), [số lượng theo lớp](split_counts.csv), [kết quả kiểm tra](split_validation.json).

Lượt chạy dùng Windows 11, Python 3.13.7, PyTorch 2.14.0+cpu, torchvision 0.29.0+cpu, NumPy 2.3.3 và Pillow 12.0.0. Cả CUDA và XPU đều không khả dụng trong bản cài này. Baseline chạy trên Intel Core Ultra 5 225H với 4 luồng PyTorch.

## ResNet trên tập 10%

ResNet-20 có 3 khối mỗi stage, độ rộng 14/28/56 kênh và **206.776 tham số trainable**, lệch **0,62%** so với ViT mặc định có **208.074** tham số. Cả hai số được đếm sau khi khởi tạo mô hình. Baseline dùng SGD với learning rate 0,05, momentum 0,9, weight decay 0,0001, batch size 64, seed tập con 0 và seed huấn luyện 0. [Cấu hình baseline](../configs/resnet_pilot.json).

| Epoch | Bước cập nhật lũy kế | Train loss | Train accuracy | Validation loss | Validation accuracy | Train | Validation |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 71 | 2,1703 | 20,96% | 1,9877 | 26,94% | 5,86 s | 1,65 s |
| 2 | 142 | 1,8155 | 30,67% | 1,7978 | 32,20% | 5,20 s | 1,65 s |
| 3 | 213 | 1,7617 | 33,33% | 1,7092 | **35,28%** | 4,79 s | 1,78 s |

Vòng lặp 3 epoch mất **20,99 giây**, trung bình khoảng **7 giây/epoch** gồm train và validation. Ngoại suy theo số batch trên cùng CPU cho khoảng **28 giây/epoch** ở mức 50% và **54 giây/epoch** ở mức 100%. Đây là ước lượng từ lượt thử 10%, chưa đo ở hai mức lớn hơn hay trên GPU.

`best.pt` ứng với epoch 3, được chọn theo validation accuracy. Test chính thức được giữ cho đánh giá sau khi chốt mô hình. Checkpoint, log và cấu hình được lưu ở `runs/resnet-10pct-cpu-seed0/`. [Log từng epoch](../runs/resnet-10pct-cpu-seed0/metrics.csv), [checkpoint tốt nhất](../runs/resnet-10pct-cpu-seed0/best.pt).

