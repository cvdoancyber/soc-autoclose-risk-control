#!/usr/bin/env bash
# Chạy mọi thực nghiệm trên stream tổng hợp, rồi trên GUIDE nếu đã chuẩn bị,
# và sinh các báo cáo.
#
# Cách dùng: scripts/run_all.sh [quick|full] [số job]
set -euo pipefail

PROFILE="${1:-quick}"
JOBS="${2:-4}"

for e in e1 e2 e3 e4 e5 e6 e7; do
    python -m autoclose.experiments.run --exp "$e" --profile "$PROFILE" --jobs "$JOBS"
done

TABLE=data/processed/guide_scored_gbm.parquet
[[ -f "$TABLE" ]] || TABLE=data/processed/guide_scored_gbm.csv.gz
if [[ -f "$TABLE" ]]; then
    for e in e1 e2 e3 e4 e5 e6; do
        python -m autoclose.experiments.run --exp "$e" --profile "$PROFILE" --jobs "$JOBS" --table "$TABLE"
    done
else
    echo "Chưa chuẩn bị GUIDE: bỏ qua các lần chạy trên dữ liệu thật (xem docs/data.md)"
fi

python -m autoclose.eval.report --results results
