# Thực nghiệm bổ sung và độ ổn định theo seed

## Kéo dài huấn luyện đến 30 epoch

Khi tăng ngân sách từ 6 lên 30 epoch, **ResNet cải thiện nhiều hơn ở mức 10% dữ liệu, còn ViT cải thiện nhiều hơn ở mức 100%**. Bốn lượt đối chứng này chỉ dùng seed 0 và đo trên 5.000 ảnh xác thực. Các kết quả kiểm thử của 18 lượt chính vẫn được báo cáo riêng.

Mỗi lượt giữ nguyên [cấu hình đã chọn ở giai đoạn 4](../stage4-kaggle/frozen.json), tập ảnh, cách tăng cường dữ liệu, batch 64 và tốc độ học cố định. Ba mốc dưới đây được tính từ cùng một lượt huấn luyện. Ở mốc $k$, lấy độ chính xác xác thực cao nhất từ epoch 1 đến $k$, ưu tiên epoch sớm hơn nếu bằng điểm. Cột cuối tính bằng điểm phần trăm.

| Mô hình | Ảnh train | 6 epoch | 15 epoch | 30 epoch | Tăng từ 6 lên 30 |
|---|---:|---:|---:|---:|---:|
| ResNet-20 | 4.500 | 40,90% | 56,12% | 66,10% | +25,20 |
| ViT | 4.500 | 30,38% | 36,60% | 43,88% | +13,50 |
| ResNet-20 | 45.000 | 78,20% | 83,18% | 85,10% | +6,90 |
| ViT | 45.000 | 52,48% | 64,02% | 68,70% | +16,22 |

Với 4.500 ảnh, khoảng cách ResNet trừ ViT tăng từ 10,52 lên 22,22 điểm. Với 45.000 ảnh, khoảng cách giảm từ 25,72 xuống 16,40 điểm. Chỉ một seed và hai mức dữ liệu chưa đủ để xác định xu hướng ở mức 50% hay thứ hạng khi hội tụ.

![Độ chính xác và mất mát trên tập xác thực theo từng epoch. Đường dọc nét đứt đánh dấu epoch 6.](duration_curves.png)

Đường cong thể hiện điểm tại từng epoch. Chẳng hạn, ResNet với 4.500 ảnh dao động từ 65,82% xuống 56,38% rồi lên 66,10% ở ba epoch cuối. Với 45.000 ảnh, cả hai mạng đạt đỉnh ở epoch 28. Ngân sách dài hơn cho phép cập nhật trọng số nhiều hơn và cũng tăng số checkpoint có thể chọn.

## Độ ổn định trong 18 lượt chính

### Sai khác theo lớp trên tập kiểm thử

Ở mức 10%, mỗi lớp có 1.000 ảnh kiểm thử. Recall là số ảnh nhận đúng chia cho 1.000. Cột cuối ghi trung bình và độ lệch chuẩn mẫu của ba seed, làm tròn sau khi tính.

| Mô hình và lớp | Seed 0 | Seed 1 | Seed 2 | Recall trung bình ± SD (%) |
|---|---:|---:|---:|---:|
| ViT, mèo | 5,60% | 8,50% | 0,50% | 4,87 ± 4,05 |
| ResNet-20, chó | 12,60% | 57,40% | 7,50% | 25,83 ± 27,46 |

ViT seed 2 đạt 32,82% trên toàn tập, cao nhất trong ba lượt ViT 10%. Tuy vậy, mô hình chỉ gán nhãn mèo 23 lần trên 10.000 ảnh và nhận đúng 5 ảnh mèo. Với ResNet, số lần gán nhãn chó lần lượt là 288, 1.827 và 151. Phân bố nhãn dự đoán thay đổi mạnh dù số ảnh kiểm thử mỗi lớp giữ nguyên. Có thể kiểm tra các số này bằng cách cộng theo cột nhãn dự đoán trong [ma trận nhầm lẫn](../stage5/confusion_counts.csv) và đọc đường chéo để tính [recall](../stage5/class_recall.csv).

### Hai checkpoint liên tiếp của ViT 10%, seed 2

Nhóm chạy lại `best.pt` và `last.pt` của `main/vit-p10-s2` trên cùng 5.000 ảnh xác thực ở chế độ `eval`, chỉ chuẩn hóa ảnh. Mỗi lớp có 500 ảnh. Bảng này dùng tập xác thực, tách biệt với 10.000 ảnh kiểm thử ở trên.

| Epoch | Dự đoán mèo | Mèo đúng | Dự đoán chó | Chó đúng | Đúng toàn tập |
|---|---:|---:|---:|---:|---:|
| 5, được chọn | 7 | 2 | 1.084 | 271 | 1.606 (32,12%) |
| 6, cuối | 108 | 39 | 61 | 21 | 1.376 (27,52%) |

Số ảnh chó nhận đúng giảm 250, còn chín lớp khác cộng lại tăng 20. Tổng số ảnh nhận đúng vì vậy giảm 230, tương ứng 4,60 điểm phần trăm. Chỉ xét độ chính xác toàn tập sẽ bỏ qua mức thay đổi lớn hơn ở từng lớp. [Số đếm của cả 10 lớp ở hai epoch](vit_p10_s2_validation.csv).

### Khoảng cách giữa hai kiến trúc

Ở mỗi mức dữ liệu và seed, lấy [độ chính xác kiểm thử](../stage4-kaggle/main_runs.csv) của ResNet trừ ViT. Đơn vị trong bảng là điểm phần trăm.

| Đại lượng | Seed 0 | Seed 1 | Seed 2 | Trung bình |
|---|---:|---:|---:|---:|
| Khoảng cách ở mức 10% | 8,95 | 11,96 | 11,24 | 10,72 |
| Khoảng cách ở mức 50% | 25,13 | 27,33 | 22,78 | 25,08 |
| Khoảng cách ở mức 100% | 24,70 | 20,50 | 21,88 | 22,36 |
| Mức thu hẹp từ 50% lên 100% | 0,43 | 6,83 | 0,90 | 2,72 |

Khoảng cách thu hẹp ở cả ba seed, song seed 1 chiếm 6,83 trong tổng số 8,16 điểm thu hẹp, tức khoảng 84%. Ở mức 10% và 50%, thay đổi seed làm thay đổi cả tập con và quá trình huấn luyện. Ở mức 100%, cả ba seed sử dụng cùng 45.000 ảnh. Do đó, ba lần lặp chỉ cho phép mô tả mức dao động quan sát được.

## Attention qua ba seed, Grad-CAM và hoán vị mảnh ảnh

- [Thống kê attention](attention_by_seed.json) dùng cùng 10.000 ảnh kiểm thử cho ba ViT học trên 45.000 ảnh. Với CLS tầng cuối (`direct`) và rollout, `peak_count_by_row` đếm số ảnh có đỉnh ở từng hàng từ trên xuống. Để tính Bảng 5, chia số đếm ở hàng cuối cho tổng của từng nhóm `all`, `correct`, `wrong`. Mỗi ô trong `mean_patch_pct` là trọng số trung bình theo phần trăm trên toàn tập.
- [Hoán vị mảnh ảnh](patch_permutation.json) dùng 5.000 ảnh xác thực, ba checkpoint ở seed huấn luyện 0 và cùng một hoán vị sinh với seed 42. Mảnh đầu ra ở vị trí `j` lấy từ vị trí `permutation[j]` của ảnh gốc, đánh số theo hàng từ 0. Bảng 6 tính độ chính xác từ `correct_before` và `correct_after`. Số ảnh đổi nhãn dự đoán được đếm riêng trong `changed_predictions`.

Trên bản clone mới, [đánh giá các checkpoint](../../README.md#đánh-giá) để tạo `test_evaluation.json` rồi [chạy phân tích lỗi](../../README.md#phân-tích-lỗi-và-attention) để tạo dự đoán trong `runs/stage5/`. Sau đó, chạy các lệnh sau từ thư mục gốc để tái lập các phép đo và hình trong [báo cáo](../final/Nhom15_DeTai03.tex). Các bước này không huấn luyện lại mô hình.

```sh
python -m scripts.report_spatial
python -m scripts.report_figures
python -m scripts.report_gradcam
python -m unittest discover -s tests -p test_report_tables.py
```

Riêng [Hình 6](../final/figures/gradcam.pdf) có thể tái tạo độc lập bằng `python -m scripts.report_gradcam`. Script dùng `runs/stage4-kaggle/main/resnet-p100-s0/best.pt` (epoch 6) và bốn ảnh 00061, 00000, 00005, 00004 trong [bảng ví dụ](../stage5/attention_examples.csv). Với mỗi ảnh, script lấy gradient của logit lớp dự đoán tại đầu ra `stage3`, tính Grad-CAM trên lưới 8×8 rồi chia cho cực đại của bản đồ đó.

Chạy `python -m scripts.report_gradcam --check` để so sánh từng byte với PDF hiện có mà không ghi đè. Dùng `--output duong/dan/gradcam.pdf` để lưu bản riêng. Khi đối chiếu, nên dùng các phiên bản trong [requirements.txt](../../requirements.txt) vì phiên bản Matplotlib và phông chữ có thể làm thay đổi tệp PDF.

Nếu chỉ cần biên dịch PDF, các hình đã có trong `reports/final/figures`. Chạy `tectonic reports/final/Nhom15_DeTai03.tex` hoặc dùng XeLaTeX với BibTeX trong thư mục `reports/final`.

## Nguồn và cách đối chiếu

[Cấu hình đối chứng](protocol.json), [120 bản ghi theo epoch](learning_curves.csv), [12 dòng tổng hợp theo mốc](validation_progress.csv) và hình trên được sao chép nguyên bản từ thư mục `accuracy-audit-e30-s0-p10-100/` trong gói Kaggle `accuracy-audit-e30-s0-p10-100-results.zip` (SHA-256 `9becfb83dec6dbbfa3d78f78f83b430b33a6b414da59834885317cdf32cf701e`).

Để tái tính bảng đầu, nhóm theo `run`, lọc `epoch <= k` và nhân giá trị lớn nhất của `val_accuracy` với 100. Kết quả khớp `best_validation_pct` ở từng mốc. Khi ghép theo mô hình, tỷ lệ dữ liệu, seed và epoch, cả 24 bản ghi của sáu epoch đầu đều khớp [nhật ký chính](../stage4-kaggle/learning_curves.csv) về số bước, loss và accuracy trên train và validation. Thời gian chạy được ghi riêng cho mỗi lượt.
