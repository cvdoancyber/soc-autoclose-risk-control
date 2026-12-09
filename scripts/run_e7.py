"""Experiment E7: generality on alert-level data (AIT-ADS, public alert sets, SOC lab).

Design: configs/experiments/e7.yaml. Extra arguments are passed on, e.g.::

    python scripts/run_e7.py --profile full --jobs 8
    python scripts/run_e7.py --table data/processed/aitads_fox_scored_gbm.parquet --set settings.window_hours=6
"""

import sys

from autoclose.experiments.run import main

if __name__ == "__main__":
    main(["--exp", "e7", *sys.argv[1:]])
