"""Thực nghiệm E7: tính tổng quát trên dữ liệu cấp alert (AIT-ADS, bộ alert công khai, SOC lab).

Thiết kế: configs/experiments/e7.yaml. Các tham số thêm được chuyển tiếp, ví dụ::

    python scripts/run_e7.py --profile full --jobs 8
    python scripts/run_e7.py --table data/processed/aitads_fox_scored_gbm.parquet --set settings.window_hours=6
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "e7", *sys.argv[1:]])
