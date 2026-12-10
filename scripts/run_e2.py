"""Thực nghiệm E2: tính hợp lệ và hiệu quả của threshold có chứng nhận (RQ2).

Thiết kế: configs/experiments/e2.yaml. Các tham số thêm được chuyển tiếp, ví dụ::

    python scripts/run_e2.py --profile full --jobs 8
    python scripts/run_e2.py --table data/processed/guide_scored_gbm.parquet
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "e2", *sys.argv[1:]])
