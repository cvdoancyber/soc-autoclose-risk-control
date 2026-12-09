"""Experiment E1: naive recalibration under selective labels (RQ1).

Design: configs/experiments/e1.yaml. Extra arguments are passed on, e.g.::

    python scripts/run_e1.py --profile full --jobs 8
    python scripts/run_e1.py --table data/processed/guide_scored_gbm.parquet
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "e1", *sys.argv[1:]])
