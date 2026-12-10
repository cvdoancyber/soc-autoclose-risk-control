"""Thực nghiệm E1: recalibration ngây thơ khi label bị chọn lọc (RQ1).

Thiết kế: configs/experiments/e1.yaml. Các tham số thêm được chuyển tiếp, ví dụ::

    python scripts/run_e1.py --profile full --jobs 8
    python scripts/run_e1.py --table data/processed/guide_scored_gbm.parquet
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "e1", *sys.argv[1:]])
