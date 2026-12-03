# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định cho cả baseline, `round0`, `round1`, `round2`; train 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh (`test_sha256`: `007b5011...`), tổng 102 box gồm `car`: 83, `truck`: 6, `pedestrian`: 13.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng `python tools/al.py init --seed 42` để chọn ngẫu nhiên 20 ảnh trải đều qua các đoạn ghi khác nhau (đảm bảo hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây), giúp tập train ban đầu bao quát đa dạng bối cảnh ánh sáng và góc đường thay vì tập trung vào một đoạn video.
- **Quy ước tôi tự thêm khi gán nhãn:** Áp dụng chặt ngưỡng chiều cao $\ge 16\text{ px}$ trên ảnh `480 × 300`; các chấm tối quá xa không rõ hình dạng xe hoặc bị che gần hết đều bỏ qua; van chỉ thấy đuôi không rõ kính bên gán mặc định `car`; bỏ hoàn toàn xe buýt, rơ-moóc và nắp capo xe quay.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.538 | 0.765 | 0.735 | 0.750 | 0.824 | 0.283 | 0.507 |
| round0 | 20 | 0.555 | 0.830 | 0.765 | 0.796 | 0.883 | 0.558 | 0.225 |
| round1 | 35 | 0.636 | 0.832 | 0.775 | 0.802 | 0.874 | 0.517 | 0.518 |
| round2 | 50 | 0.651 | 0.786 | 0.794 | 0.790 | 0.885 | 0.597 | 0.470 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng IoU 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 60 / 0 / 1 / 7 / 5 | `d19_025.jpg` (uncertainty `0.9503`, 9 box) và `d19_086.jpg` (uncertainty `0.9486`, 6 box): nhiều xe đan xen, kích thước nhỏ ở xa và dễ nhầm giữa `car` với `truck` hoặc lẫn chi tiết nền. |
| round2 | 15 / 15 | 42 / 0 / 0 / 3 / 0 | `d19_207.jpg` (uncertainty `0.8419`, 4 box) và `d19_192.jpg` (uncertainty `0.8403`, 10 box): mật độ phương tiện cao, một số vật bị che khuất một phần hoặc gần ngưỡng kích thước. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** So với `baseline` (`mAP50 = 0.538`, `Precision = 0.765`, `Recall = 0.735`), sau 2 vòng active learning (`round2`, 50 ảnh) `mAP50` tăng lên `0.651` (+0.113), `Recall` tăng từ `0.735` lên `0.794` (+0.059), `F1` tăng từ `0.750` lên `0.790`.
- **Lớp cải thiện nhiều nhất và lớp kém nhất:**
  - `truck` cải thiện nhiều nhất: `AP50` tăng từ `0.283` (baseline) lên `0.597` (`round2`, +0.314), do model học được ranh giới `truck` vs `car` và bỏ rơ-moóc theo đúng guideline của bộ test.
  - `car` ổn định và đạt cao nhất (`0.824` → `0.885`) nhờ số lượng mẫu áp đảo (83/102 box test, 130 box train qua 3 vòng).
  - `pedestrian` kém nhất (`0.507` ở baseline → tụt còn `0.225` ở `round0` → phục hồi lên `0.518` ở `round1` và `0.470` ở `round2`, `Recall = 0.308` với `fn = 9`): nguyên nhân do số mẫu người đi bộ rất ít (`round0` chỉ có 6 box, `round1` thêm 3 box, `round2` thêm 7 box), kích thước người nhỏ và dễ bị sót khi `imgsz=640` với `freeze=23`.
- **Lỗi theo ID ảnh (trên `round2`):**
  - **Ví dụ bỏ sót (FN):** Trong `d19_042.jpg`, model bỏ sót 1 `truck` (cao `20.0 px`) và 1 `pedestrian` (cao `31.0 px`); trong `d19_115.jpg`, model bỏ sót `car` và `pedestrian` đều sát ngưỡng `16.0 px`. Giả thuyết: các vật nhỏ gần ngưỡng `16 px` bị mất chi tiết đặc trưng khi qua backbone đã đóng băng (`freeze=23`), cộng với việc lớp `pedestrian` có quá ít mẫu train nên confidence không vượt ngưỡng.
  - **Ví dụ nhận nhầm (FP):** Trong `d19_042.jpg`, model dự đoán nhầm 1 `car` (`conf = 0.290`, cao `20.3 px`) — khả năng cao là nhận nhầm chính chiếc `truck` bị bỏ sót thành `car` do ở xa khó phân biệt thùng xe; trong `d19_145.jpg`, model dự đoán dư 1 `car` (`conf = 0.793`, cao `16.5 px`) có thể là xe nhỏ ở xa không đạt chuẩn rõ nét khi chốt test.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:** Vòng 0 chọn ngẫu nhiên trải đều (20 ảnh) nên chứa nhiều khung hình thoáng, ít ca biên. Từ vòng 1–2, model chủ động chọn các ảnh có nhiều xe chồng lấn, ánh sáng phức tạp hoặc vật ở ranh giới lớp (`car`/`truck`) nơi confidence gần `0.5`, giúp số box cần sửa giảm mạnh từ vòng 1 (1 đổi lớp, 7 thêm, 5 xóa) xuống vòng 2 (chỉ thêm 3 box, không cần sửa hay xóa box nào).

## 5. Giới hạn

- **Giới hạn của bộ test 30 ảnh từ ba đoạn ghi:** 30 ảnh từ 3 đoạn ghi có số lượng mẫu rất lệch (`car`: 83, trong khi `truck`: 6 và `pedestrian`: 13). Chỉ cần dự đoán sai hoặc lệch IoU trên 1–2 box `truck` hoặc `pedestrian` là `AP50` của lớp đó dao động rất mạnh (ví dụ `pedestrian` nhảy từ `0.225` lên `0.518` rồi `0.470`), nên khó kết luận chắc chắn về khả năng tổng quát hóa ngoài 3 đoạn ghi này.
- **Điểm dừng và hướng tiếp theo nếu có thêm 2 giờ:** Tôi dừng ở `round2` (50 ảnh train) vì đã hoàn thành đủ 2 vòng bắt buộc theo rubric và xu hướng `mAP50` tăng ổn định (`0.538 → 0.555 → 0.636 → 0.651`). Nếu có thêm 2 giờ, tôi sẽ chạy tiếp `round3` kết hợp bổ sung ảnh có `pedestrian` từ pool, kiểm tra kỹ các ca `FP/FN` trong `preview.jpg` và thử mở khóa một phần backbone (giảm `freeze`) ở một nhánh thí nghiệm riêng để cải thiện phát hiện vật nhỏ.
