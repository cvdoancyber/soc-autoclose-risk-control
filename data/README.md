# data/

Dữ liệu cục bộ, được git bỏ qua.

* `raw/guide/`: các file CSV của GUIDE tải từ Kaggle (`scripts/download_guide.sh`).
* `raw/ait-ads/`, `raw/lab/`, ...: các nguồn dữ liệu cấp alert cho E7.
* `processed/`: các bảng chuẩn do `scripts/prepare_guide.sh` và
  `python -m autoclose.data.prepare_alerts` tạo ra, kèm file `_meta.json` và
  file `_report.json` của scorer.

Xem `docs/data.md`.
