"""Ablations around the main configuration (configs/experiments/ablations.yaml).

Usage: python scripts/run_ablations.py --profile full --jobs 8
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "ablations", *sys.argv[1:]])
