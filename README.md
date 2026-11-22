# ViT-CNN-AIT3001

So sánh ViT và ResNet khi thay đổi lượng dữ liệu huấn luyện trên CIFAR-10. Xem [kế hoạch](PLAN.md), [chuẩn bị dữ liệu và baseline](reports/days_1_5.md) và [kết quả ngày 6–9 cùng đối chiếu nguyên tắc thí nghiệm](reports/days_6_9.md).

## Chạy trên máy cá nhân

Dùng Python 3.13. Nếu đã có môi trường phù hợp, đặt `$projectPython` thành đường dẫn tới Python của môi trường đó. Ví dụ sau tạo một môi trường mới trên Windows bằng PowerShell.

```powershell
$python313 = "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
& $python313 -m venv .venv
$projectPython = ".\.venv\Scripts\python.exe"
& $projectPython -m pip install -r requirements.txt
```

Từ thư mục project, chạy các lệnh sau bằng Python 3.13 của môi trường vừa chọn. Dùng `--download` để tải và giải nén dữ liệu hoặc bỏ cờ này nếu đã có thư mục `data/raw/cifar-10-batches-py/`.

```powershell
& $projectPython -m scripts.prepare_data --download
& $projectPython -m unittest discover -s tests -v
& $projectPython -m scripts.check_vit --run-dir runs/vit-tiny-local
& $projectPython -m scripts.train --model resnet --device auto --run-dir runs/resnet-10pct-local
& $projectPython -m scripts.train --model vit --device auto --run-dir runs/vit-10pct-local
```

Nếu máy chủ gốc tải chậm, có thể lưu [bản CIFAR-10 từ MIT Open Learning](https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python) vào `data/raw/cifar-10-python.tar.gz` rồi chạy lại lệnh chuẩn bị với `--download`. torchvision kiểm tra archive và các batch đã giải nén.

## Cấu hình và kết quả

[Cấu hình ResNet](configs/resnet_pilot.json) dùng ResNet-20 với 14 kênh ở lớp đầu, còn [cấu hình ViT](configs/vit_pilot.json) dùng patch 4×4 và 4 tầng encoder. Hai lượt thử dùng cùng tập 10% (4.500 ảnh), validation cố định (5.000 ảnh), batch size 64, seed lấy mẫu và huấn luyện đều bằng 0, và 3 epoch. Cả hai dùng cùng vòng lặp train/validation. `--device auto` chọn CUDA khi có, hoặc dùng CPU. Đổi `--run-dir` cho mỗi lượt chạy.

`scripts.check_vit` dùng 20 ảnh train cố định trên CPU để kiểm tra attention, gradient và khả năng học thuộc. Kết quả cùng ID ảnh được ghi trong `summary.json` của lượt kiểm tra đó.

- `run_config.json` lưu cấu hình hiệu lực, seed, SHA-256 của các tập train và validation, môi trường và số tham số trainable.
- `metrics.csv` lưu loss, top-1 accuracy dạng 0–1, số bước cập nhật lũy kế và thời gian train/validation theo epoch.
- `best.pt` lưu epoch có validation accuracy cao nhất. Khi bằng điểm, giữ epoch đến trước. `last.pt` lưu epoch cuối. `summary.json` ghi lại kết quả tốt nhất và thời gian toàn lượt.
