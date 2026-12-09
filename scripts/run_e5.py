"""Experiment E5: heterogeneous and new tenants (RQ4).

Design: configs/experiments/e5.yaml. Extra arguments are passed on, e.g.::

    python scripts/run_e5.py --profile full --jobs 8
    python scripts/run_e5.py --table data/processed/guide_scored_gbm.parquet
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "e5", *sys.argv[1:]])
