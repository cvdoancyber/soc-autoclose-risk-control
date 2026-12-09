"""Experiment E4: drift over time and the adaptive target (RQ4).

Design: configs/experiments/e4.yaml. Extra arguments are passed on, e.g.::

    python scripts/run_e4.py --profile full --jobs 8
    python scripts/run_e4.py --table data/processed/guide_scored_gbm.parquet
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "e4", *sys.argv[1:]])
