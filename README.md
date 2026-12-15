# ViT-CNN-AIT3001

So sánh ViT và ResNet khi thay đổi lượng dữ liệu huấn luyện trên CIFAR-10. Kết quả Kaggle gồm 18 lượt chính và ablation positional embedding. [Báo cáo kết quả, đường cong học và phân tích](reports/days_10_14.md), [kế hoạch](PLAN.md), [chuẩn bị dữ liệu và baseline](reports/days_1_5.md), [kiểm chứng ViT](reports/days_6_9.md).

Giai đoạn 5 bổ sung confusion matrix ở cả ba mức dữ liệu, recall theo lớp, chênh lệch train–validation và attention trên 20 ảnh test dự đoán đúng/sai. [Báo cáo phân tích lỗi và inductive bias](reports/days_15_17.md).

[Báo cáo LaTeX](reports/final/Nhom15_DeTai03.tex) và [thực nghiệm bổ sung](reports/supplementary/README.md) phân tích biến động theo lớp, seed và kết quả kéo dài huấn luyện đến 30 epoch. Bốn lượt chạy dài chỉ dùng validation ở seed 0. Bảng chính giữ nguyên kết quả test qua ba seed ở 6 epoch.

## Demo giai đoạn 6

Trên Windows, chạy [run_demo.cmd](run_demo.cmd) sau khi cài thư viện và giải nén `stage4-results.zip` vào `runs/`. Có thể mở demo từ thư mục gốc bằng Python của project.

```powershell
python -m scripts.demo --open
```

Chọn một trong sáu ảnh mẫu hoặc tải ảnh lên để xem nhãn và xác suất 10 lớp của ViT và ResNet-20. Có thể đổi mức dữ liệu, seed, chuyển giữa attention CLS tầng cuối và rollout, tải kết quả JSON. Demo chạy trên CPU với checkpoint có sẵn, không cần bộ dữ liệu đầy đủ. [Cài đặt, cấu trúc checkpoint và kịch bản trình diễn](demo/README.md).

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

## Huấn luyện giai đoạn 4 trên Kaggle

1. Tạo một **Dataset riêng tư** trên Kaggle từ [gói đầu vào ZIP](runs/kaggle-input/stage4-kaggle-input.zip). Gói gồm mã nguồn, CIFAR-10 và 11 mảng chỉ số train/validation đã kiểm tra ở giai đoạn 1.
2. Import [notebook giai đoạn 4](kaggle/stage4.ipynb), dùng **Add Input** để gắn dataset vừa tạo và bật **Settings → Accelerator → GPU**. Có thể tắt Internet. Notebook tự tìm gói dữ liệu và dùng PyTorch CUDA của Kaggle. [Hướng dẫn Kaggle Notebooks](https://www.kaggle.com/docs/notebooks).
3. Chọn **Save Version → Save & Run All**. Script chạy 8 lượt tinh chỉnh, chốt cấu hình bằng validation, sau đó chạy 18 lượt chính và 2 lượt ViT tắt positional embedding. Lượt đối chứng dùng ViT cùng seed và cùng tập con trong loạt chính.
4. Khi notebook báo `Saved /kaggle/working/stage4-results.zip`, tải **`stage4-results.zip`** trong mục **Output** và gửi lại để đánh giá test, tổng hợp trung bình ± độ lệch chuẩn và vẽ đường cong học. ZIP chứa cấu hình đã khóa, log từng epoch và checkpoint tốt nhất/cuối của cả 28 lượt.

Có thể chạy lại cell trong cùng phiên để tiếp tục từ lượt đã lưu xong trong `/kaggle/working/stage4-kaggle`. Trên máy cá nhân, sau khi có dữ liệu CIFAR-10, lệnh `python kaggle/prepare_input.py` tạo lại gói đầu vào tại đường dẫn trên. [Script huấn luyện Kaggle](kaggle/train_stage4.py), [thiết kế thí nghiệm](configs/stage4.json).

## Tái lập giai đoạn 4 trên máy cá nhân

Sau khi chuẩn bị CIFAR-10, chạy hai lệnh sau từ thư mục project. Lệnh đầu chạy lưới 2 learning rate × 2 weight decay cho từng mô hình trên tập 10%, chọn theo validation, ghi `frozen.json`, rồi huấn luyện 18 lượt chính và 2 lượt ViT tắt positional embedding. Đối chứng bật positional embedding lấy từ loạt chính cùng seed. [Thiết kế đã dùng](configs/stage4.json).

```powershell
& $projectPython -m scripts.stage4 --run-dir runs/stage4-repeat --device cpu --cpu-threads 4
& $projectPython -m scripts.stage4_report --run-dir runs/stage4-repeat --output-dir reports/stage4-repeat
```

Chạy lại lệnh đầu với cùng thư mục để tiếp tục từ lượt đã hoàn thành gần nhất. Lệnh thứ hai kiểm tra cấu hình, tập chia, số epoch, số bước và lựa chọn checkpoint của toàn bộ loạt trước khi đánh giá trên 10.000 ảnh test. Với ZIP kết quả từ Kaggle, giải nén vào `runs/`, rồi dùng `--run-dir runs/stage4-kaggle --output-dir reports/stage4-kaggle --device cpu` cho lệnh báo cáo trên máy này. [Bảng kết quả theo seed](reports/stage4-kaggle/main_runs.csv), [thống kê qua ba seed](reports/stage4-kaggle/main_summary.csv).

## Tái lập giai đoạn 5

Sau khi có kết quả đánh giá giai đoạn 4, chạy lệnh sau bằng môi trường Python đã chọn.

```powershell
& $projectPython -m scripts.stage5 --run-dir runs/stage4-kaggle --output-dir reports/stage5 --cache-dir runs/stage5 --cpu-threads 4
```

Script kiểm tra 18 checkpoint, tính dự đoán trên test và đánh giá train/validation với cùng checkpoint ở chế độ `eval`. Dự đoán từng ảnh được lưu trong `runs/stage5` để tiếp tục từ các lượt đã hoàn tất. Bảy hình, các bảng số liệu, ID ảnh và tensor attention được xuất vào `reports/stage5`. Attention dùng ViT 100%, seed 0, lấy ảnh đầu tiên đúng và sai của mỗi lớp theo ID. [Cách đọc hình và kết quả](reports/days_15_17.md).

## Kiểm tra ảnh hưởng của thời lượng trên Kaggle

[Notebook đối chứng](kaggle/accuracy_audit.ipynb) giữ nguyên mô hình và siêu tham số đã khóa của giai đoạn 4, chạy lâu hơn để kiểm tra ảnh hưởng của ngân sách sáu epoch. Mặc định có **4 lượt: ResNet và ViT, tập 10% và 100%, seed 0, 30 epoch**. Mốc 6/15/30 được lấy từ cùng một lượt huấn luyện, chọn checkpoint theo validation trong từng mốc. [Thiết kế đối chứng](configs/accuracy_audit.json).

1. Tạo Dataset riêng tư trên Kaggle từ [gói đối chứng](runs/kaggle-input/accuracy-audit-input.zip), rồi gắn Dataset vào notebook mới.
2. Import notebook, bật GPU trong **Settings → Accelerator**, chọn **Save Version → Save & Run All**. Không cần Internet. Notebook tự kiểm tra gói, chạy bộ kiểm thử và huấn luyện bằng GPU; runner không cho phép huấn luyện CPU/local.
3. Tải `accuracy-audit-e30-s0-p10-100-results.zip` trong Output. Gói chứa cấu hình, log, best/last checkpoint của từng lượt, bảng đối chiếu validation và đường cong. Tên ZIP thay đổi theo cấu hình.

Có thể đổi `EPOCHS` thành 60/100, `SEEDS` thành `[0, 1, 2]`, hoặc thêm 0.5 vào `FRACTIONS` ở cell cấu hình. Mặc định 4 lượt 30 epoch ước tính khoảng 30–40 phút trên T4 dựa trên log cũ; thời gian thực tế tùy phiên Kaggle. Các lượt đã hoàn thành được giữ khi chạy lại cùng cấu hình trong cùng phiên. Lượt bị ngắt giữa chừng chạy lại từ đầu. ZIP được cập nhật sau từng lượt; bảng và hình tổng hợp xuất khi hoàn thành toàn bộ.

`duration_comparison.csv` ghi riêng điểm Kaggle cũ, điểm tốt nhất trong 6 epoch đầu của lượt mới, điểm tốt nhất trong toàn bộ ngân sách và chênh lệch giữa hai mốc của lượt mới. `validation_progress.csv` ghi các mốc trung gian. `validation_summary.csv` chỉ có SD khi chạy nhiều seed. Đối chứng dùng **validation**, không chấm lại test; một seed chỉ phục vụ chẩn đoán. Learning rate giữ nguyên trong toàn bộ lượt để chỉ thay đổi thời lượng. Muốn kiểm tra scheduler hoặc augmentation cần một đối chứng riêng.

Để đóng gói lại sau khi sửa notebook hoặc mã nguồn, dùng `python kaggle/prepare_accuracy_input.py`. Lệnh này chỉ đóng gói các tệp có sẵn bằng thư viện chuẩn, không nạp PyTorch hay chạy mô hình.
