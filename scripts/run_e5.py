"""Thực nghiệm E5: tenant khác nhau và tenant mới (RQ4).

Thiết kế: configs/experiments/e5.yaml. Các tham số thêm được chuyển tiếp, ví dụ::

    python scripts/run_e5.py --profile full --jobs 8
    python scripts/run_e5.py --table data/processed/guide_scored_gbm.parquet
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "e5", *sys.argv[1:]])
