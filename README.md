# ViT-CNN-AIT3001

Dự án so sánh **Vision Transformer (ViT)** và **ResNet-20 (CNN)** trên bài toán phân loại ảnh CIFAR-10 khi thay đổi số ảnh huấn luyện. Hai mô hình có số tham số gần bằng nhau và được huấn luyện từ đầu trên cùng các tập ảnh.

[Báo cáo PDF](reports/final/Nhom15_DeTai03.pdf) · [Kết quả chính](#kết-quả-chính) · [Cài đặt](#cài-đặt) · [Tải dữ liệu](#tải-dữ-liệu) · [Đánh giá](#đánh-giá) · [Huấn luyện](#huấn-luyện) · [Kiểm thử](#kiểm-thử)

**Để chấm lại các mô hình đã huấn luyện**, hãy [cài đặt môi trường](#cài-đặt), [tải CIFAR-10](#tải-dữ-liệu) và [chạy đánh giá trên CPU](#đánh-giá). Bản clone đã có đủ checkpoint của 18 lượt chính và 2 lượt đối chứng. Bạn có thể bỏ qua phần huấn luyện.

## Kết quả chính

Trong thí nghiệm **6 epoch trên Kaggle**, ResNet-20 đạt độ chính xác cao hơn ViT ở cả ba mức dữ liệu. Bảng dưới ghi độ chính xác top-1 trên 10.000 ảnh kiểm thử (test), tính theo trung bình ± độ lệch chuẩn mẫu của ba seed `0`, `1`, `2`.

| Tỷ lệ dữ liệu | Số ảnh huấn luyện | ResNet-20 (%) | ViT (%) |
| ---: | ---: | ---: | ---: |
| 10% | 4.500 | 42,20 ± 1,99 | 31,48 ± 1,21 |
| 50% | 22.500 | 69,27 ± 0,81 | 44,19 ± 1,76 |
| 100% | 45.000 | 75,60 ± 2,46 | 53,24 ± 0,87 |

[Số liệu theo seed](reports/stage4-kaggle/main_runs.csv) · [Bảng tổng hợp](reports/stage4-kaggle/main_summary.csv) · [Đường cong học](reports/stage4-kaggle/learning_curves.png)

## Cài đặt

Dự án đã được kiểm thử trên **Python 3.13** với PyTorch chạy trên CPU. Cần Git để tải mã nguồn. Nếu đã có bản sao dự án, mở terminal tại thư mục chứa `README.md` và bỏ qua bước tải mã.

```sh
git clone https://github.com/nengoiladang/ViT-CNN-AIT3001.git
cd ViT-CNN-AIT3001
```

Tạo và kích hoạt môi trường ảo theo hệ điều hành.

**Windows (PowerShell)**

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux hoặc macOS (Bash/Zsh)**

```sh
python3.13 -m venv .venv
source .venv/bin/activate
```

Nếu PowerShell chặn kích hoạt môi trường, dùng `.\.venv\Scripts\python.exe` thay cho `python` trong các lệnh bên dưới.

Cài các thư viện trong [requirements.txt](requirements.txt). Chạy lệnh này và các lệnh tiếp theo từ thư mục gốc dự án.

```sh
python -m pip install -r requirements.txt
```

Để dùng GPU NVIDIA, chọn bản PyTorch và torchvision tương thích với CUDA theo [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/).

## Tải dữ liệu

```sh
python -m scripts.prepare_data --download
```

Lệnh trên tải [CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html) vào `data/raw/`, kiểm tra dữ liệu và tạo hoặc đối chiếu các chỉ số chia tập trong [data/indices/](data/indices/). Khi thành công, chương trình in `"prepared": true`.

- **Nếu đã giải nén dữ liệu** vào `data/raw/cifar-10-batches-py/`, chạy `python -m scripts.prepare_data`.
- **Nếu tải chậm**, lưu [bản sao từ MIT Open Learning](https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python) thành `data/raw/cifar-10-python.tar.gz` rồi chạy lại lệnh có `--download`.

Theo [cấu hình dữ liệu](configs/data.json), chương trình tách 5.000 trong 50.000 ảnh huấn luyện gốc làm tập xác thực (validation), mỗi lớp 500 ảnh. Ba tỷ lệ 10%, 50% và 100% tính trên **45.000 ảnh còn lại**. Tập test chính thức được giữ riêng. Xem [số ảnh mỗi lớp](reports/split_counts.csv) và [ảnh mẫu](reports/cifar10_validation_samples.png).

## Đánh giá

Sau khi chuẩn bị dữ liệu, chạy lệnh này từ thư mục gốc dự án. Lệnh dùng các checkpoint trong [runs/stage4-kaggle/](runs/stage4-kaggle/) và ghi báo cáo mới vào `runs/eval-stage4/`.

```sh
python -m scripts.stage4_report --run-dir runs/stage4-kaggle --output-dir runs/eval-stage4 --device cpu
```

Chương trình kiểm tra cấu hình, tập chia và nhật ký của 20 lượt, sau đó đánh giá từng `best.pt` trên 10.000 ảnh test. Cả `best.pt` và `last.pt` đều cần có mặt để kiểm tra tính đầy đủ của mỗi lượt.

| Tệp trong `runs/eval-stage4/` | Kết quả | Bản tham chiếu |
| --- | --- | --- |
| `main_summary.csv` | Trung bình và độ lệch chuẩn qua ba seed | [6 nhóm kết quả](reports/stage4-kaggle/main_summary.csv) |
| `main_runs.csv` | Điểm từng mô hình, mức dữ liệu và seed | [18 lượt chính](reports/stage4-kaggle/main_runs.csv) |
| `ablation.csv` | ViT khi bật và tắt mã vị trí | [2 cặp đối chứng](reports/stage4-kaggle/ablation.csv) |
| `learning_curves.png` | Độ chính xác và loss theo epoch | [Đường cong học](reports/stage4-kaggle/learning_curves.png) |

Lần đầu trên bản clone mới, chương trình tính dự đoán từ trọng số mô hình. Các lần sau, chương trình dùng lại `test_evaluation.json` trong thư mục từng lượt nếu checkpoint và giao thức vẫn khớp. Git bỏ qua những tệp này. Đổi `--output-dir` chỉ thay đổi nơi xuất báo cáo.

## Huấn luyện

Sau khi chuẩn bị dữ liệu, chọn một trong hai cách chạy.

- **[Chạy thử](#chạy-thử-từng-mô-hình)** trong 3 epoch để kiểm tra môi trường và xem điểm validation.
- **Chạy thí nghiệm đầy đủ** [trên máy cá nhân](#thí-nghiệm-đầy-đủ-trên-máy-cá-nhân) hoặc [trên Kaggle](#thí-nghiệm-đầy-đủ-trên-kaggle) để tái lập bảng kết quả trên tập test.

### Chạy thử từng mô hình

Chạy một hoặc cả hai lệnh dưới đây. Mỗi lượt dùng 4.500 ảnh, batch size 64 và seed 0. `--device auto` chọn CUDA nếu có, nếu không sẽ dùng CPU. Mỗi lượt cần một thư mục `--run-dir` chưa tồn tại.

```sh
python -m scripts.train --model resnet --device auto --run-dir runs/resnet-10pct-local
python -m scripts.train --model vit --device auto --run-dir runs/vit-10pct-local
```

| Mô hình | Kiến trúc | Bộ tối ưu | Cấu hình mặc định |
| --- | --- | --- | --- |
| ResNet-20 | Lớp đầu có 14 kênh | SGD | [resnet_pilot.json](configs/resnet_pilot.json) |
| ViT | Patch 4×4, 4 tầng encoder, 4 đầu attention | AdamW | [vit_pilot.json](configs/vit_pilot.json) |

Để thay đổi số epoch hoặc tỷ lệ dữ liệu, sao chép tệp cấu hình tương ứng, chỉnh `epochs` hoặc `fraction` (`0.1`, `0.5`, `1.0`) rồi truyền đường dẫn bản sao qua `--config`.

### Thí nghiệm đầy đủ trên máy cá nhân

```sh
python -m scripts.stage4 --run-dir runs/stage4-repeat --device cpu --cpu-threads 4
```

Có thể đổi `--device cpu` thành `--device cuda` nếu PyTorch nhận GPU. Theo [thiết kế thí nghiệm](configs/stage4.json), chương trình thực hiện **28 lượt** theo thứ tự sau.

1. **8 lượt tinh chỉnh** trên 10% dữ liệu để chọn tốc độ học và weight decay theo điểm validation, sau đó lưu cấu hình vào `frozen.json`.
2. **18 lượt chính** cho 2 mô hình × 3 mức dữ liệu × 3 seed, mỗi lượt 6 epoch.
3. **2 lượt đối chứng** tắt mã vị trí (positional embedding) của ViT ở mức 10% và 100%, seed 0.

Nếu bị gián đoạn, chạy lại cùng lệnh với cùng cấu hình. Chương trình bỏ qua các lượt đã hoàn tất và chạy lại lượt bị ngắt từ đầu.

### Thí nghiệm đầy đủ trên Kaggle

Để chạy 28 lượt trên GPU Kaggle, trước tiên đóng gói mã nguồn, dữ liệu và chỉ số chia tập trên máy cá nhân.

```sh
python kaggle/prepare_input.py
```

1. Tạo Dataset riêng tư trên Kaggle từ `runs/kaggle-input/stage4-kaggle-input.zip`.
2. Nhập [notebook stage4.ipynb](kaggle/stage4.ipynb), chọn **Add Input** để gắn Dataset và bật **Settings → Accelerator → GPU**.
3. Chọn **Save Version → Save & Run All**. Notebook có thể chạy khi tắt Internet.
4. Tải `stage4-results.zip` từ **Output** về thư mục gốc dự án. Giải nén vào thư mục mới `runs/kaggle-repeat/` để giữ nguyên các checkpoint đi kèm bản clone.

```sh
python -m zipfile -e stage4-results.zip runs/kaggle-repeat
```

### Xem điểm validation sau khi chạy thử

`scripts.train` tự đánh giá trên 5.000 ảnh validation sau mỗi epoch. Để xem kết quả tốt nhất, chạy lệnh tương ứng với mô hình đã huấn luyện.

```sh
python -m json.tool runs/resnet-10pct-local/summary.json
python -m json.tool runs/vit-10pct-local/summary.json
```

| Tệp trong mỗi thư mục chạy | Nội dung |
| --- | --- |
| `summary.json` | Epoch tốt nhất (`best_epoch`), độ chính xác validation (`best_val_accuracy`, ví dụ `0.3528` tương ứng 35,28%) và thời gian chạy |
| `metrics.csv` | Loss, độ chính xác trên thang 0–1, số bước cập nhật và thời gian từng epoch |
| `best.pt` | Checkpoint có độ chính xác validation cao nhất, ưu tiên epoch sớm hơn nếu bằng điểm |
| `last.pt` | Checkpoint sau epoch cuối |
| `run_config.json` | Cấu hình, seed, môi trường, số tham số và mã băm của các chỉ số train và validation |

### Đánh giá sau khi tự huấn luyện

Với thí nghiệm đầy đủ trên máy cá nhân, dùng thư mục đã truyền cho `scripts.stage4`.

```sh
python -m scripts.stage4_report --run-dir runs/stage4-repeat --output-dir reports/stage4-repeat --device cpu
```

Với kết quả Kaggle mới, dùng thư mục con chứa `protocol.json` sau khi giải nén.

```sh
python -m scripts.stage4_report --run-dir runs/kaggle-repeat/stage4-kaggle --output-dir reports/stage4-kaggle-repeat --device cpu
```

## Phân tích và thí nghiệm bổ sung

### Phân tích lỗi và attention

Sau bước [đánh giá](#đánh-giá), chạy lệnh dưới đây để phân tích 18 lượt chính trên CPU. Nếu tự huấn luyện, dùng cùng `--run-dir` như khi đánh giá và chọn thư mục đầu ra, bộ nhớ đệm riêng cho thí nghiệm đó.

```sh
python -m scripts.stage5 --run-dir runs/stage4-kaggle --output-dir runs/analysis-stage5 --cache-dir runs/stage5 --cpu-threads 4
```

Chương trình lưu dự đoán từng ảnh trong `--cache-dir` và xuất ma trận nhầm lẫn, recall theo lớp, chênh lệch giữa train và validation cùng bản đồ attention của 20 ảnh test vào `--output-dir`. Xem [phân tích lỗi](reports/days_15_17.md) và [hướng dẫn tái tạo Grad-CAM, hoán vị patch và các hình trong báo cáo](reports/supplementary/README.md).

### Đối chứng 30 epoch trên Kaggle

```sh
python kaggle/prepare_accuracy_input.py
```

Tạo Dataset riêng tư từ `runs/kaggle-input/accuracy-audit-input.zip`, gắn vào [notebook đối chứng](kaggle/accuracy_audit.ipynb), bật GPU và chọn **Save Version → Save & Run All**. Tải `accuracy-audit-e30-s0-p10-100-results.zip` từ **Output** nếu dùng cấu hình mặc định.

[Cấu hình mặc định](configs/accuracy_audit.json) giữ nguyên siêu tham số đã chọn và chạy hai mô hình ở mức 10% và 100% với seed 0. Các mốc 6, 15 và 30 epoch chỉ đo trên **validation**. Có thể thay đổi `EPOCHS`, `SEEDS` và `FRACTIONS` trong notebook. Xem [kết quả theo mốc](reports/supplementary/validation_progress.csv).

Khi clone bằng Git, [.gitattributes](.gitattributes) giữ kiểu xuống dòng của các tệp mà thí nghiệm gốc kiểm tra bằng mã băm. Nếu notebook báo sai mã băm, hãy kiểm tra xem trình soạn thảo có tự đổi kiểu xuống dòng hoặc định dạng lại tệp hay không.

## Kiểm thử

Chạy tất cả các bài kiểm thử từ thư mục gốc dự án.

```sh
python -m unittest discover -s tests -v
```

Sau khi chuẩn bị CIFAR-10, có thể kiểm tra thêm attention, gradient và khả năng học thuộc 20 ảnh cố định của ViT trên CPU. Đọc trường `passed` trong `runs/vit-tiny-local/summary.json` sau khi chạy.

```sh
python -m scripts.check_vit --run-dir runs/vit-tiny-local
```

## Cấu trúc dự án

| Thư mục | Nội dung |
| --- | --- |
| [configs/](configs/) | Cấu hình dữ liệu, mô hình và thí nghiệm |
| [data/indices/](data/indices/) | Chỉ số chia tập, tên lớp và thông tin kiểm tra tính toàn vẹn |
| `data/raw/` | Dữ liệu CIFAR-10 tải về máy |
| [src/](src/) | Mã nguồn ResNet, ViT, chia tập và xử lý ảnh |
| [scripts/](scripts/) | Các lệnh chuẩn bị dữ liệu, huấn luyện, đánh giá và tạo hình |
| [kaggle/](kaggle/) | Notebook và mã đóng gói dữ liệu, chạy thí nghiệm trên GPU |
| [tests/](tests/) | Các bài kiểm thử tự động |
| [runs/](runs/) | Checkpoint và nhật ký đã chọn cho báo cáo. Các kết quả chạy mới và bộ nhớ đệm chỉ lưu trên máy |
| [reports/](reports/) | Bảng số liệu, biểu đồ và báo cáo |

## Tài liệu

- [Kế hoạch dự án](PLAN.md)
- [Chuẩn bị dữ liệu và mô hình cơ sở](reports/days_1_5.md)
- [Kiểm chứng ViT](reports/days_6_9.md)
- [So sánh hai mô hình và đánh giá vai trò của mã vị trí](reports/days_10_14.md)
- [Báo cáo cuối kỳ (PDF)](reports/final/Nhom15_DeTai03.pdf) · [Mã nguồn LaTeX](reports/final/Nhom15_DeTai03.tex)
