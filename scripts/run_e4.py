"""Thực nghiệm E4: drift theo thời gian và adaptive target (RQ4).

Thiết kế: configs/experiments/e4.yaml. Các tham số thêm được chuyển tiếp, ví dụ::

    python scripts/run_e4.py --profile full --jobs 8
    python scripts/run_e4.py --table data/processed/guide_scored_gbm.parquet
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "e4", *sys.argv[1:]])
