"""Experiment E2: validity and efficiency of the certified threshold (RQ2).

Design: configs/experiments/e2.yaml. Extra arguments are passed on, e.g.::

    python scripts/run_e2.py --profile full --jobs 8
    python scripts/run_e2.py --table data/processed/guide_scored_gbm.parquet
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "e2", *sys.argv[1:]])
