# Reproducibility

## Environment

* Python 3.10 or newer; the Docker image uses Python 3.11.
* Runtime dependencies: numpy, scipy, pandas, scikit-learn, PyYAML,
  matplotlib, joblib. Optional: LightGBM (gradient-boosting scorer; otherwise
  scikit-learn's histogram gradient boosting) and pyarrow (Parquet; otherwise
  gzip CSV).
* Everything runs on CPU. The simulator is light; the one heavy step is the
  one-off preparation of GUIDE (a few GB of CSV), which fits on a workstation
  with 32-64 GB of memory.

```bash
python -m pip install -e ".[all]"      # or ".[dev]" without LightGBM and pyarrow
```

Docker:

```bash
docker build -t soc-autoclose-risk-control .
docker run --rm -v "$PWD/results:/work/results" soc-autoclose-risk-control           # quick profile
docker run --rm -v "$PWD/results:/work/results" -v "$PWD/data:/work/data" \
    soc-autoclose-risk-control make guide-runs PROFILE=full JOBS=16
```

## What is recorded

Each result directory has `config.json` with the experiment, profile, number
of streams, seed, every resolved configuration (settings, data options,
method options, factor values), the running time, the package versions and
the git commit (with a flag when the working tree had uncommitted changes).
`runs.parquet` keeps one row per (configuration, method, stream, window), so
every table and figure can be rebuilt from it with `make report`.

## Randomness

* The base seed is `run.seed` in `configs/default.yaml` (2026), overridable
  with `--seed`.
* Synthetic stream `k` uses seed `seed + k`; table streams use the generator
  `default_rng([seed, k])` for the tenant bootstrap and drift injection.
* Within a stream the audit lottery and the label delays come from common
  random numbers (`u_audit`, `z_delay`) shared by all methods and
  configurations, so differences between methods are paired.
* The window used for the independent validity counts is drawn from
  `default_rng([seed, stream])`, before any result is looked at.
* Two runs with the same seed give identical results; this is a test
  (`tests/test_sim.py`).

## Checks that run with the tests

* With every label observed ($p_i = 1$), the weighted estimate equals the
  plain estimate on full labels.
* Monte Carlo: the average of $Z_i(\tau)$ over audit lotteries equals
  $P(Y=1)(R(\tau) - \beta)$ for the HT and DR proxies, even with a wrong model.
* On synthetic streams with known risk, the violation frequency of P1 stays
  below $\delta$ (`pytest -m slow`).
* The calibrator never receives a label that is unobserved or not yet mature
  (the `CalibrationSet` constructor refuses it, and a test spies on the
  simulator).
* Same seed, same output.

## Running time

Measured on one core: one closed-loop run of P1 on a two-week synthetic stream
(about 170,000 incidents, 200 grid points) takes about 0.6 s, P4 about 1.2 s,
the uncertified baselines about 0.15 s. The full profile of all experiments is
about 20 CPU-hours and parallelises over streams (`--jobs`), so a few hours on
a 16-core workstation. The quick profile of everything takes a few minutes.

## Rebuilding every table and figure

```bash
make full JOBS=16          # synthetic streams, full grids, then reports
make main JOBS=16          # main configurations with 500 streams
make guide                 # download and prepare GUIDE (once)
make guide-runs PROFILE=full JOBS=16
make report                # results/README.md indexes every report.md
```

## Data provenance

GUIDE and the alert data sets are not redistributed; `scripts/` downloads or
reads them and rebuilds every table, and `<table>_meta.json` records how each
table was built. Raw and processed data and results are ignored by git.
