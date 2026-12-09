"""Experiment E6: label delay and label noise (RQ4).

Design: configs/experiments/e6.yaml. Extra arguments are passed on, e.g.::

    python scripts/run_e6.py --profile full --jobs 8
    python scripts/run_e6.py --table data/processed/guide_scored_gbm.parquet
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "e6", *sys.argv[1:]])
