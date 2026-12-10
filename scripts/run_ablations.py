"""Ablation quanh cấu hình chính (configs/experiments/ablations.yaml).

Cách dùng: python scripts/run_ablations.py --profile full --jobs 8
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "ablations", *sys.argv[1:]])
