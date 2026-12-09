# data/

Local data, ignored by git.

* `raw/guide/`: GUIDE CSV files from Kaggle (`scripts/download_guide.sh`).
* `raw/ait-ads/`, `raw/lab/`, ...: alert-level sources for E7.
* `processed/`: canonical tables built by `scripts/prepare_guide.sh` and
  `python -m autoclose.data.prepare_alerts`, with their `_meta.json` and
  scorer `_report.json` files.

See `docs/data.md`.
