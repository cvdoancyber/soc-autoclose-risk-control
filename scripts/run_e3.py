"""Thực nghiệm E3: audit chủ động (Neyman) và estimator doubly robust (RQ3).

Thiết kế: configs/experiments/e3.yaml. Các tham số thêm được chuyển tiếp, ví dụ::

    python scripts/run_e3.py --profile full --jobs 8
    python scripts/run_e3.py --table data/processed/guide_scored_gbm.parquet
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "e3", *sys.argv[1:]])
