# Kế hoạch bài tập lớn: So sánh Vision Transformer và CNN

## 1. Mục tiêu và phạm vi

So sánh Vision Transformer (ViT) và CNN khi thay đổi lượng dữ liệu huấn luyện, qua đó đánh giá vai trò của inductive bias trong mỗi loại kiến trúc.

- **Thời gian:** 3 tuần (21 ngày), tính từ ngày bắt đầu triển khai.
- **Quy mô nhóm dự kiến:** 3 thành viên.
- **Đầu vào:** ảnh RGB kích thước nhỏ, 32×32 hoặc 64×64.
- **Đầu ra mô hình:** nhãn dự đoán và phân phối xác suất trên các lớp.
- **Đầu ra nghiên cứu:** bảng so sánh, đường cong học, phân tích lỗi và attention map.
- **Kiến thức liên quan:** self-attention, Transformer, patch embedding, ViT và residual learning.
- **Dữ liệu chính:** CIFAR-10, ảnh RGB 32×32.
- **Dữ liệu bổ sung nếu đủ thời gian:** CIFAR-100 hoặc Tiny-ImageNet.

### Yêu cầu tối thiểu

1. Tự cài đặt ViT nhỏ bằng PyTorch.
2. So sánh với ResNet có số tham số tương đương, mục tiêu chênh lệch không quá khoảng 10%.
3. Huấn luyện và đánh giá ở ba mức dữ liệu: **10%, 50% và 100%**.
4. Tổng hợp kết quả và thảo luận ảnh hưởng của lượng dữ liệu đối với hai kiến trúc.

### Phần mở rộng

- Trực quan hóa attention map của ViT; có thể bổ sung Grad-CAM cho CNN.
- Thực hiện ablation để hỗ trợ phân tích.
- Thử DeiT hoặc Swin, hoặc bổ sung một dataset, khi thí nghiệm chính đã hoàn thành.
- Phân tích inductive bias và các trường hợp dự đoán sai.

## 2. Phân công dự kiến

| Thành viên | Trách nhiệm chính | Phối hợp |
|---|---|---|
| TV1 | Cài đặt ViT và chạy thí nghiệm ViT | Tích hợp pipeline, trích xuất attention, viết phần phương pháp |
| TV2 | Chuẩn bị dữ liệu, cài đặt ResNet và thí nghiệm data scaling | Chuẩn hóa quy trình huấn luyện, đo tài nguyên, viết phần thực nghiệm |
| TV3 | Tổng hợp kết quả, phân tích attention và lỗi | Kiểm tra đánh giá, trực quan hóa, điều phối báo cáo và slide |
| Cả nhóm | Đọc tài liệu, thống nhất thiết kế thí nghiệm | Rà soát báo cáo, hoàn thiện demo và tập thuyết trình |

## 3. Tiến độ 3 tuần

| Thời gian | Giai đoạn | Công việc cụ thể | Phụ trách | Kết quả cần đạt |
|---|---|---|---|---|
| **Tuần 1 — Ngày 1–3** | Đọc 2–3 bài báo chính, chuẩn bị dữ liệu, chạy thử môi trường | Đọc ViT, ResNet và tham khảo DeiT; thống nhất câu hỏi nghiên cứu. Cài PyTorch, kiểm tra GPU, tải CIFAR-10. Tách validation cố định, tạo các tập con 10%/50%/100% có cân bằng lớp. Chạy thử pipeline tải dữ liệu và huấn luyện. | Cả nhóm; TV2 phụ trách dữ liệu | Tóm tắt tài liệu; môi trường hoạt động; các tập dữ liệu và seed được lưu; ước lượng thời gian chạy. |
| **Tuần 1 — Ngày 4–5** | Cài đặt và chạy baseline | Xây dựng ResNet phù hợp ảnh 32×32. Hoàn thiện vòng lặp train/validation, lưu checkpoint, ghi loss, accuracy và thời gian. Chạy thử trên 10% dữ liệu. | TV2 chính; TV3 hỗ trợ đánh giá | Baseline CNN chạy ổn định; log và checkpoint; số tham số được thống kê. |
| **Tuần 1–2 — Ngày 6–9** | Cài đặt phương pháp chính | Tự cài ViT bằng PyTorch: patch embedding, positional embedding, class token, multi-head self-attention, MLP, residual và LayerNorm. Thử patch 4×4; điều chỉnh kích thước hai mô hình để số tham số chênh lệch không quá khoảng 10%. Kiểm tra khả năng học trên một tập rất nhỏ và chạy thử 10% dữ liệu. | TV1 chính; TV2 tích hợp pipeline; TV3 kiểm tra attention | ViT tự cài đặt hoạt động; bảng cấu hình và số tham số; hai mô hình dùng chung quy trình đánh giá. |
| **Tuần 2 — Ngày 10–14** | Thí nghiệm, ablation, tinh chỉnh siêu tham số | Tinh chỉnh learning rate và weight decay với ngân sách tương đương cho hai mô hình. Chốt cấu hình rồi chạy 2 mô hình × 3 mức dữ liệu × 3 seed. Thực hiện ablation nhỏ, chẳng hạn ViT có/không positional embedding tại mức 10% và 100%. | TV1 phụ trách ViT; TV2 phụ trách CNN; TV3 tổng hợp | Bảng kết quả chính gồm 18 lượt chạy; accuracy trung bình ± độ lệch chuẩn; đường cong học; kết quả ablation. |
| **Tuần 3 — Ngày 15–17** | Phần mở rộng, phân tích lỗi, trực quan hóa | Vẽ attention map trên ảnh dự đoán đúng và sai; có thể bổ sung Grad-CAM cho CNN. Phân tích confusion matrix, các lớp dễ nhầm, chênh lệch train–validation và ảnh hưởng của lượng dữ liệu. Chỉ thử thêm DeiT/Swin hoặc CIFAR-100 nếu thí nghiệm chính đã hoàn thành. | TV3 chính; TV1 hỗ trợ attention; TV2 hỗ trợ phân tích | Bộ hình trực quan; phân tích lỗi và inductive bias; kết quả mở rộng nếu có. |
| **Tuần 3 — Ngày 18–21** | Hoàn thiện báo cáo, slide, demo | Ngày 18–19 viết và rà soát báo cáo; ngày 20 hoàn thiện slide và demo; ngày 21 chạy thử toàn bộ, tập thuyết trình và dự phòng sửa lỗi. Demo nhận ảnh, trả nhãn dự đoán, phân phối xác suất và attention map của ViT. | Cả nhóm | Báo cáo, slide, mã nguồn kèm README, cấu hình chạy, checkpoint và demo hoàn chỉnh. |

## 4. Nguyên tắc thiết kế thí nghiệm

### Dữ liệu và khả năng tái lập

- Tách validation cố định trước khi lấy mẫu các tập huấn luyện.
- Tỷ lệ 10%/50%/100% được tính trên phần dữ liệu dành cho huấn luyện còn lại sau khi tách validation; ghi rõ số ảnh tương ứng trong báo cáo.
- Với mỗi seed, tạo các tập con lồng nhau: tập 10% nằm trong tập 50%, tập 50% nằm trong tập 100%.
- Giữ tỷ lệ lớp cân bằng và dùng cùng tập con cho ViT và ResNet ở cùng seed.
- Lưu seed, chỉ số mẫu, cấu hình, log và checkpoint để có thể tái lập kết quả.

### So sánh công bằng

- Huấn luyện từ đầu cho cả ViT và ResNet trong so sánh chính, tránh ảnh hưởng của dữ liệu tiền huấn luyện.
- Đếm và báo cáo số tham số thực tế; điều chỉnh kiến trúc để mức chênh lệch không quá khoảng 10%.
- Dùng cùng tiền xử lý, augmentation cơ bản, batch size và số epoch tối đa nếu tài nguyên cho phép.
- Tinh chỉnh siêu tham số với ngân sách tương đương cho hai mô hình, chỉ dựa trên validation.
- Ghi cả số bước cập nhật và thời gian huấn luyện: cùng số epoch nhưng khác lượng dữ liệu sẽ có chi phí tính toán khác nhau.
- Chốt cấu hình trước khi chạy loạt thí nghiệm chính.

### Đánh giá và diễn giải

- Giữ test độc lập; chỉ dùng validation để chọn siêu tham số và checkpoint.
- Không điều chỉnh mô hình theo kết quả test.
- Báo cáo accuracy trung bình ± độ lệch chuẩn qua 3 seed cho mỗi cấu hình chính.
- Phân tích thêm loss, đường cong học, confusion matrix và chênh lệch train–validation.
- Diễn giải kết quả trong phạm vi dataset, kiến trúc và ngân sách đã thử; không mặc định CNN phải thắng khi ít dữ liệu hoặc ViT phải thắng ở mức 100%.

## 5. Ma trận thí nghiệm và bảng kết quả

Thí nghiệm chính gồm **2 mô hình × 3 tỷ lệ dữ liệu × 3 seed = 18 lượt chạy**. Các lượt chạy thử, tinh chỉnh siêu tham số, ablation và mở rộng không nằm trong con số này.

Kết quả Kaggle dùng checkpoint đã chọn trên validation để đánh giá 10.000 ảnh test CIFAR-10. Accuracy là trung bình ± độ lệch chuẩn mẫu qua ba seed. Thời gian là số giây train trung bình cho 6 epoch trên Tesla T4. [Bảng 18 lượt](reports/stage4-kaggle/main_runs.csv), [đường cong học và phân tích](reports/days_10_14.md).

| Tỷ lệ dữ liệu | ResNet-20 · test (%) | ViT · test (%) | Tham số ResNet / ViT | Giây train ResNet / ViT |
|---|---:|---:|---:|---:|
| 10% · 4.500 ảnh | 42,20 ± 1,99 | 31,48 ± 1,21 | 206.776 / 208.074 | 14,45 / 14,35 |
| 50% · 22.500 ảnh | 69,27 ± 0,81 | 44,19 ± 1,76 | 206.776 / 208.074 | 69,86 / 69,97 |
| 100% · 45.000 ảnh | 75,60 ± 2,46 | 53,24 ± 0,87 | 206.776 / 208.074 | 138,09 / 141,04 |

**Ablation trên seed 0.** Bật positional embedding tăng accuracy test của ViT từ 29,07% lên 31,15% ở mức 10% và từ 44,02% lên 53,11% ở mức 100%. [Hai cặp đối chứng](reports/stage4-kaggle/ablation.csv).

**Giai đoạn 5 đã hoàn thành.** Đã xuất confusion matrix cho hai mô hình ở cả ba mức dữ liệu, recall và các cặp nhầm theo lớp, chênh lệch train–validation qua ba seed, attention tầng cuối và attention rollout trên 10 ảnh đúng cùng 10 ảnh sai. Báo cáo phân tích ảnh hưởng của lượng dữ liệu, inductive bias và giới hạn của thiết lập sáu epoch. [Báo cáo ngày 15–17](reports/days_15_17.md).

## 6. Tài liệu đọc chính

1. **An Image Is Worth 16×16 Words: Transformers for Image Recognition at Scale — ViT.** Tập trung vào kiến trúc, patch embedding và thí nghiệm về quy mô dữ liệu. [Đọc bài báo](https://arxiv.org/abs/2010.11929).
2. **Deep Residual Learning for Image Recognition — ResNet.** Tập trung vào residual block và kiến trúc CNN làm baseline. [Đọc bài báo](https://arxiv.org/abs/1512.03385).
3. **Training Data-Efficient Image Transformers & Distillation Through Attention — DeiT.** Tham khảo cách huấn luyện Transformer hiệu quả về dữ liệu và hướng mở rộng distillation. [Đọc bài báo](https://proceedings.mlr.press/v139/touvron21a.html).

## 7. Sản phẩm bàn giao

- [x] Mã nguồn ViT tự cài đặt bằng PyTorch và baseline ResNet.
- [x] Pipeline dữ liệu với các mức 10%/50%/100%, validation cố định và seed được lưu.
- [x] Cấu hình, log, checkpoint và hướng dẫn tái lập trong README.
- [x] Bảng kết quả của 18 lượt chạy chính, kèm trung bình và độ lệch chuẩn.
- [x] Đường cong học cho cả hai mô hình và ba mức dữ liệu.
- [x] Confusion matrix, attention map và phân tích lỗi.
- [x] Kết quả ablation positional embedding ở mức 10% và 100%.
- [x] [Đối chứng 30 epoch](reports/supplementary/README.md) tại 10% và 100%, chỉ dùng validation ở seed 0 (mở rộng).
- [x] [Nguồn báo cáo](reports/final/Nhom15_DeTai03.tex) giải thích phương pháp, thiết lập thí nghiệm, kết quả, inductive bias và giới hạn nghiên cứu.
- [x] [Demo](demo/README.md) nhận ảnh, trả nhãn, phân phối xác suất và attention map của ViT.
- [ ] Slide thuyết trình.

## 8. Ưu tiên và phương án dự phòng

- Dùng thời gian chạy thử ở tuần 1 để chọn kích thước mô hình và số epoch phù hợp với GPU của nhóm.
- Khi thiếu thời gian, ưu tiên ViT tự cài, ResNet tương đương tham số, đủ ba mức dữ liệu và đánh giá lặp lại.
- Cắt thử nghiệm mô hình hoặc dataset bổ sung trước khi giảm phạm vi thí nghiệm chính.
- Dành ngày 21 cho kiểm tra khả năng chạy lại, tập thuyết trình và sửa lỗi cuối cùng.
