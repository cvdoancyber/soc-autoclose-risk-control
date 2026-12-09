#!/usr/bin/env bash
# Run every experiment on synthetic streams, then on GUIDE if it has been
# prepared, and write the reports.
#
# Usage: scripts/run_all.sh [quick|full] [jobs]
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
    echo "GUIDE not prepared: skipping real-data runs (see docs/data.md)"
fi

python -m autoclose.eval.report --results results
