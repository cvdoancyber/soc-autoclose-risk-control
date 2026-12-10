"""Thực nghiệm E6: label delay và label nhiễu (RQ4).

Thiết kế: configs/experiments/e6.yaml. Các tham số thêm được chuyển tiếp, ví dụ::

    python scripts/run_e6.py --profile full --jobs 8
    python scripts/run_e6.py --table data/processed/guide_scored_gbm.parquet
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "e6", *sys.argv[1:]])
