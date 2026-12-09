#!/usr/bin/env bash
# Build the incident tables from GUIDE and score them.
#
#   1. incident table (one row per incident, evidence up to 15 minutes after
#      the first alert, leakage rules of docs/data.md);
#   2. the same with 20% of detectors held out of training (new-detector
#      scenario of E4);
#   3. scores s and calibrated probabilities m from the logistic, GBM and
#      rule-based scorers (each table also gets the degraded-scorer columns
#      used by the scorer drift of E4).
#
# With VARIANTS=1 it also builds the sensitivity tables of E6: BenignPositive
# counted as positive, and decision times of 0 and 60 minutes.
#
# Usage: scripts/prepare_guide.sh [raw directory, default data/raw/guide]
# Add NROWS=200000 to try it on the first rows only.
set -euo pipefail

RAW="${1:-data/raw/guide}"
OUT=data/processed
EXTRA=()
if [[ -n "${NROWS:-}" ]]; then EXTRA=(--nrows "$NROWS"); fi
mkdir -p "$OUT"

prepare() {  # prepare <name> [options for autoclose.data.guide]
    local name="$1"
    shift
    python -m autoclose.data.guide --train "$RAW/GUIDE_Train.csv" --out "$OUT/${name}.parquet" "$@" "${EXTRA[@]}"
}

score() {  # score <table name> <scorer>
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
