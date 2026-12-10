# Notebooks

Notebook chỉ dùng để khám phá và minh họa; mọi kết quả báo cáo trong luận văn
đều lấy từ `scripts/` và `configs/` (xem `docs/reproducibility.md`).

* `01_synthetic_walkthrough.ipynb`: một stream tổng hợp, so sánh recalibration
  ngây thơ với recalibration có chứng nhận, rủi ro và automation theo từng
  window.

Nên thêm khi đã chuẩn bị xong GUIDE: một notebook kiểm toán bảng incident
(khoảng thời gian, số incident theo ngày, theo tenant và theo detector, tỷ lệ
label, các trường có thể làm lộ verdict) và một notebook về báo cáo của scorer
(AUROC, AUPRC, calibration, đường FNR theo threshold).
