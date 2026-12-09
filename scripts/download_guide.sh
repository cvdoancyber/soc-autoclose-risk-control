#!/usr/bin/env bash
# Download GUIDE (Microsoft Security Incident Prediction) from Kaggle.
#
# Needs the Kaggle command-line tool (pip install kaggle) and an API token in
# ~/.kaggle/kaggle.json (Kaggle > Settings > API > Create New Token).
# The data are published by Microsoft on Kaggle under their own licence (see the
# dataset page); they are not redistributed in this repository.
#
# Usage: scripts/download_guide.sh [output directory, default data/raw/guide]
set -euo pipefail

OUT="${1:-data/raw/guide}"
mkdir -p "$OUT"
kaggle datasets download -d Microsoft/microsoft-security-incident-prediction -p "$OUT" --unzip
ls -lh "$OUT"
