"""Experiment E3: active (Neyman) audits and the doubly robust estimator (RQ3).

Design: configs/experiments/e3.yaml. Extra arguments are passed on, e.g.::

    python scripts/run_e3.py --profile full --jobs 8
    python scripts/run_e3.py --table data/processed/guide_scored_gbm.parquet
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "e3", *sys.argv[1:]])
