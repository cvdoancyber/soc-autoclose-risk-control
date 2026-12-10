#!/usr/bin/env bash
# Tải GUIDE (Microsoft Security Incident Prediction) từ Kaggle.
#
# Cần Kaggle CLI (pip install kaggle) và API token trong ~/.kaggle/kaggle.json
# (Kaggle > Settings > API > Create New Token).
# Dữ liệu do Microsoft công bố trên Kaggle theo giấy phép riêng (xem trang của
# bộ dữ liệu); repo này không phát hành lại dữ liệu.
#
# Cách dùng: scripts/download_guide.sh [thư mục đích, mặc định data/raw/guide]
set -euo pipefail

OUT="${1:-data/raw/guide}"
mkdir -p "$OUT"
kaggle datasets download -d Microsoft/microsoft-security-incident-prediction -p "$OUT" --unzip
ls -lh "$OUT"
