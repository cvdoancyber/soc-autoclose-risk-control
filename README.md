# soc-autoclose-risk-control

Certified auto-closing of security alerts under selective labels.

A security operations center (SOC) auto-closes the incidents whose score
falls below a threshold and sends the rest to analysts. Picking that threshold
from past verdicts is harder than it looks: an incident that was auto-closed
never gets a verdict, so the true incidents the threshold misses are exactly
the ones that leave no trace in the data. Recalibrating on the labels that
happen to be observed therefore underestimates the miss rate, and the
threshold drifts upward over time.

This repository implements and evaluates a way to choose the threshold with a
finite-sample guarantee that holds despite the missing labels:

> In every recalibration window, the chosen threshold `tau` satisfies
> `P( FNR(tau) <= beta ) >= 1 - delta`, where FNR is the share of true
> incidents that are auto-closed.

It is the code base of a master's thesis on audit-calibrated risk control for
alert triage. Everything needed to rerun the experiments is here: the method,
a closed-loop simulator, data pipelines for GUIDE and alert-level data sets,
seven pre-registered experiments (E1-E7) with their statistics, and tests.

## How it works

1. **Audit lottery.** Every auto-closed incident is sent to an analyst anyway
   with a known probability `pi(x) >= pi_min` (uniform, or concentrated near
   the threshold by a Neyman allocation). Escalated incidents are always
   labeled, so each incident `i` is labeled with a known probability `p_i`.
2. **Design-based estimate.** Labels are reweighted by `1 / p_i`
   (Horvitz-Thompson) or combined with the model probability `m(x)` (doubly
   robust). Both are unbiased without modelling why labels are missing.
3. **Linear constraint.** `FNR(tau) <= beta` holds exactly when the mean of
   `Z_i(tau) = u_i (1{s_i <= tau} - beta)` is at most 0, so each candidate
   threshold only needs an upper confidence bound on a bounded mean.
4. **Testing by betting.** A betting martingale (Waudby-Smith and Ramdas)
   tests `E[Z(tau)] > 0`; Hoeffding and empirical Bernstein bounds are kept
   for comparison. Each term's range comes from the audit floor that was in
   force when the incident arrived.
5. **Fixed-sequence selection.** Candidates are tested from the most
   conservative upwards and the walk stops at the first failure (RCPS / Learn
   then Test): no union bound over the grid is needed because the FNR grows
   with `tau`.
6. **Closed loop.** At the end of every window the threshold is recalibrated
   on the last `K` windows whose labels have matured (decided at least
   `L_max` hours ago, so label delays cannot bias the estimate).

Extensions: a doubly robust proxy, active audits, an adaptive target for drift
(ACI, tightening only), per-tenant-group (Mondrian) certificates, and
density-ratio weights for new tenants. The mathematics is in
[docs/method.md](docs/method.md).

## Methods compared

| Code | Method | Labels used | Guarantee |
|---|---|---|---|
| B0 | fixed threshold chosen on fully labeled history | history only | none |
| B1 | per-window recalibration on observed labels, unweighted | escalated + audited | none (biased) |
| B2 | two-threshold split conformal on observed labels | escalated + audited | only with full, exchangeable labels |
| B3 | audit-only certificate of the false-omission rate (constant audit rate, martingale test) | audited only | FOR, constant audit rate |
| P1 | IPW + betting bound + fixed-sequence testing, uniform audits | all, weighted | FNR, within window (A1-A4) |
| P1-FOR | P1 with the FOR linearisation, for the comparison with B3 | all, weighted | FOR |
| P2 / P2-DR | P1 with active (Neyman) audits / with the doubly robust proxy | all, weighted | FNR |
| P3 | P1 with a sliding window and an adaptive target | all, weighted | empirical under drift |
| P4 | P1 per tenant group (Mondrian, `delta / G`), optional density-ratio weights | all, weighted | per group |
| Oracle | largest threshold with FNR <= beta on the hidden labels of the window | hidden labels | reference for automation |

## Repository layout

```
configs/                 default.yaml and one YAML per experiment (E1-E7, ablations)
docs/                    method, experiments, data, reproducibility; docs/vi: Vietnamese
notebooks/               walkthrough on a synthetic stream (no experiment runs from notebooks)
scripts/                 data download/preparation, one wrapper per experiment, report builder
src/autoclose/
  calib/                 calibration set, estimators, bounds, threshold selection, baselines,
                         Mondrian groups, adaptive target, density-ratio weights
  sim/                   closed-loop simulator: audit designs, label delays, methods, runner
  data/                  synthetic streams with exact risk, GUIDE, AIT-ADS, alert sets, SOC lab, drift
  features/              time-safe feature helpers (out-of-fold rates, trailing counts)
  scorers/               logistic, gradient boosting, rule-based scorers with calibrated m(x)
  eval/                  statistics, summaries, figures, pre-registered criteria and reports
  experiments/           grid expansion and the experiment runner
tests/                   unit, pipeline, simulator and statistical validity tests
```

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/cvdoancyber/soc-autoclose-risk-control.git
cd soc-autoclose-risk-control
python -m pip install -e ".[dev]"          # add ,lightgbm,parquet for the full setup
make test                                   # fast tests (about 15 s)
make test-all                               # includes the slow statistical tests
```

Without `lightgbm` the gradient-boosting scorer falls back to scikit-learn's
`HistGradientBoostingClassifier`; without `pyarrow` tables are written as
`.csv.gz` instead of Parquet.

## Quick start (synthetic data, a few minutes)

```bash
python -m autoclose.experiments.run --exp e1 --profile quick     # or: make e1
python -m autoclose.eval.report                                  # writes results/*/*/report.md
make quick                                                       # all experiments, quick profile
```

Each run writes `results/<experiment>/<profile>/`: the per-window records
(`runs.parquet`), a summary per configuration and method (`summary.csv`),
`config.json` (resolved configuration, seeds, package versions, code revision),
figures, and after `make report` a `report.md` with the tables, paired tests
and the verdict of each pre-registered criterion. The quick profile is a smoke
test with small streams and 10 replicates; use `--profile full` (200
replicates, full factor grid) or `--profile main` (main configuration, 500
replicates) for results.

The method can also be used directly:

```python
from autoclose.calib import CalibrationSet, rcps_threshold

cs = CalibrationSet(s=scores, y=labels_or_nan, observed=observed, p=propensities, floor=floors)
tau = rcps_threshold(cs, level=0.05, delta=0.10)        # largest certified threshold, or -inf
auto_close = new_scores <= tau
```

`labels_or_nan` must be `NaN` wherever the label was not observed; the
constructor refuses visible hidden labels.

## Real data

**GUIDE** (Microsoft Security Incident Prediction, about 1M incidents from
about 6,100 organisations) is not redistributed here. With the Kaggle
command-line tool configured:

```bash
make guide                     # scripts/download_guide.sh + scripts/prepare_guide.sh
make guide-runs PROFILE=full   # E1-E6 on data/processed/guide_scored_gbm.parquet
```

The preparation builds one row per incident from the evidence available 15
minutes after its first alert, removes post-triage fields, computes history
features out of fold, splits time into history (S1, 40%), warm-up (S2, 10%) and
evaluation (S3, 50%), holds out 20% of tenants for E5 and fits the scorers on
S1 only. Details and leakage rules: [docs/data.md](docs/data.md).

**Alert-level data** (E7): AIT-ADS, public alert sets in JSON lines and SOC lab
alerts joined with an attack log are turned into the same table with
`python -m autoclose.data.prepare_alerts` (leave-one-scenario-out splits for
AIT-ADS).

## Experiments

| | Question | Methods | Main factors | Pre-registered criterion (rejection rule) |
|---|---|---|---|---|
| E1 | Does naive recalibration violate? (H1) | B0, B1, B2, P1 | beta x audit rate x window | binomial test fails to show violations for both B1 and B2 in most configurations |
| E2 | Validity and efficiency (H2a, H2b) | B3, P1, P1-FOR | beta x bound x budget | simultaneous lower CP bound > delta anywhere; median automation < 50% of oracle at beta = 0.05, 2% audits |
| E3 | Do active audits save labels? (H3) | P1, P2, P2-DR | budget x pi_min x scorer | median audit saving at equal automation < 30%, or its 95% interval contains 0 |
| E4 | Drift over time (H4a) | P1, P3 | drift type x speed x K x gamma | deployment violation of P3 > 2 delta in most drift scenarios |
| E5 | Heterogeneous and new tenants (H4b) | P1, P4 | groups x weights | worst-group difference not significant (Wilcoxon, Holm) |
| E6 | Label delay and noise (H4c) | P1, P2 | audit delay (x BenignPositive x decision time on GUIDE) | violation > delta with matured labels |
| E7 | Generality on alert data | B1, B2, B3, P1, P2 | beta x budget | conclusions of E1-E3 change direction |

Statistics: violations are counted on one randomly pre-selected window per
replicate stream (independent observations) with Clopper-Pearson intervals,
other intervals use a cluster bootstrap over streams, paired comparisons use
the Wilcoxon signed-rank test with a bootstrap interval for the median
difference and Holm's correction. Full protocol:
[docs/experiments.md](docs/experiments.md).

## Reproducibility

Every replicate stream has its own seed and common random numbers (audit
lottery and label delays) shared by all methods, so comparisons are paired.
Two runs with the same seed give identical results (tested). The full profile
takes roughly 20 CPU-hours for all experiments and parallelises over streams
(`--jobs`). A Docker image reproduces the environment: see
[docs/reproducibility.md](docs/reproducibility.md).

## Scope and limitations

The guarantee is about the population that produced the calibration window
(A1: exchangeability within the window). Under drift the threshold is applied
to a later window, where it holds only approximately; E4 measures how far.
Audits are simulated with a known lottery; in production every draw must be
logged. Analyst verdicts are treated as ground truth. Adaptive adversaries
reacting to the threshold are out of scope.

## Citation

See [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE). The data sets keep their own licences.
