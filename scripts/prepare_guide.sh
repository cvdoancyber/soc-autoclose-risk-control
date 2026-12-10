#!/usr/bin/env bash
# Dựng các bảng incident từ GUIDE và chấm điểm chúng.
#
#   1. bảng incident (mỗi incident một dòng, bằng chứng đến 15 phút sau alert
#      đầu tiên, quy tắc chống leakage trong docs/data.md);
#   2. bảng tương tự nhưng giữ lại 20% detector khỏi huấn luyện (kịch bản
#      detector mới của E4);
#   3. score s và xác suất đã calibrate m từ các scorer logistic, GBM và
#      rule-based (mỗi bảng có thêm các cột của scorer suy giảm, dùng cho drift
#      của scorer trong E4).
#
# Với VARIANTS=1, script dựng thêm các bảng phân tích độ nhạy cho E6:
# BenignPositive tính là dương, và thời điểm quyết định 0 và 60 phút.
#
# Cách dùng: scripts/prepare_guide.sh [thư mục dữ liệu thô, mặc định data/raw/guide]
# Thêm NROWS=200000 để thử trên các dòng đầu.
set -euo pipefail

RAW="${1:-data/raw/guide}"
OUT=data/processed
EXTRA=()
if [[ -n "${NROWS:-}" ]]; then EXTRA=(--nrows "$NROWS"); fi
mkdir -p "$OUT"

prepare() {  # prepare <tên> [tùy chọn cho autoclose.data.guide]
    local name="$1"
    shift
    python -m autoclose.data.guide --train "$RAW/GUIDE_Train.csv" --out "$OUT/${name}.parquet" "$@" "${EXTRA[@]}"
}

score() {  # score <tên bảng> <scorer>
    python -m autoclose.scorers.train --table "$OUT/$1.parquet" --scorer "$2" --out "$OUT/${1/incidents/scored}_$2.parquet"
}

prepare guide_incidents
for scorer in logistic gbm rule; do score guide_incidents "$scorer"; done

prepare guide_newdet_incidents --holdout-detector-frac 0.2
score guide_newdet_incidents gbm

if [[ "${VARIANTS:-0}" == "1" ]]; then
    prepare guide_bp_incidents --bp-as-positive
    prepare guide_d0_incidents --delta-minutes 0
    prepare guide_d60_incidents --delta-minutes 60
    for name in guide_bp_incidents guide_d0_incidents guide_d60_incidents; do score "$name" gbm; done
fi

ls -lh "$OUT"
