# Experiments

Seven experiments test the hypotheses of the thesis; an eighth set of runs
gives one-factor-at-a-time ablations. Each experiment is one YAML file in
`configs/experiments/`, which lists the methods, the factor grid of each
profile, the pre-registered criteria and the paired comparisons. Everything is
run from scripts and configuration files, never from notebooks.

## Common protocol

* **Replicate streams.** Synthetic streams are drawn with their own seed
  (`seed + stream`). Real tables are resampled by tenant (bootstrap of
  organisations, each keeping its own timeline). Every method sees the same
  streams and the same common random numbers for the audit lottery and the
  label delays, so methods are compared in pairs.
* **Phases.** History S1 (first 40% in time) trains the scorer and fixes the
  historical threshold B0; warm-up S2 (next 10%) runs B0 with uniform audits
  at $q_0 = 5\%$; evaluation S3 (last 50%) is the closed loop, in windows of
  24 hours by default.
* **Defaults** (`configs/default.yaml`): $\beta = 0.05$, $\delta = 0.10$,
  $K = 3$ windows of calibration memory, audit budget $b = 2\%$ of auto-closed
  incidents, $\pi_{\min} = b/2$, escalation delay log-normal with median 2 h,
  audit delay median 8 h ($\sigma = 0.5$), maturity $L_{\max}$ = 99th
  percentile of the slower delay (about 26 h), 200 grid points.
* **Profiles.** `quick`: 10 streams of 10 days at 300 incidents per hour and a
  reduced grid, a smoke test; `full`: the full factor grid, 200 streams;
  `main`: the main configuration only, 500 streams.

## Metrics (per window, `sim/runner.py`)

| Column | Meaning |
|---|---|
| `viol_in` | the FNR of the chosen threshold on the calibration population exceeds $\beta$ (the event bounded by M2); exact on synthetic data, on all hidden labels otherwise |
| `viol_dep` | the same on the next window, where the threshold is applied (effect of drift) |
| `viol_for_in` | FOR violation for methods that certify the FOR (B3, P1-FOR) |
| `automation`, `rel_automation` | auto-closed share, and its ratio to the oracle of the window |
| `audit_rate` | audited share of auto-closed incidents |
| `missed_per_1000` | true incidents auto-closed and not audited, per 1,000 incidents |
| `load_per_day` | escalations plus audits per day |
| `worst_group_viol_in` | in-window violation in the worst tenant group (shared evaluation groups) |
| `fnr_hajek_in` | design-based estimate of the FNR of the chosen threshold (reporting) |
| `after_drift`, `backlog` | window after a change point; analyst backlog when a capacity is set |

## Statistics (`eval/stats.py`, `eval/metrics.py`, `eval/report.py`)

* **Validity.** Windows of one stream are dependent, so violations are
  counted on one window per stream, drawn at random from the stream index and
  the seed before looking at results. A one-sided binomial test of
  "frequency $\le \delta$" shows violations of the baselines (H1). For methods
  that claim a guarantee, the lower Clopper-Pearson bound at 95% confidence,
  simultaneous over all configurations of the experiment (Bonferroni), is
  compared with $\delta$ (H2a, H4c). Frequencies over all windows get a cluster
  bootstrap interval over streams.
* **Efficiency.** Paired differences between two methods on the same stream;
  Wilcoxon signed-rank test, bootstrap 95% interval for the median difference,
  Holm's correction within each experiment.
* **Audit savings (H3).** For every stream, the automation reached by P1 at
  each budget is matched on P2's automation-versus-budget curve (made
  nondecreasing and interpolated); the saving is $1 - b_{P2}/b_{P1}$. The median
  over streams and budgets gets a cluster bootstrap interval.
* **Recovery after drift.** Windows from the change point until the
  deployment violation frequency is back under $\delta$ after having exceeded
  it.

`python -m autoclose.eval.report` writes `report.md` next to each result with
the validity and automation tables, the paired comparisons, the recovery table
and the verdict of each criterion ("supported", "rejected", "not evaluable").
Verdicts from quick runs are smoke tests, not evidence.

## Pre-registration

The hypotheses, the rejection rules, the main configuration and the primary
metrics are fixed before the main runs. The thresholds 50% of oracle (H2b),
30% savings (H3) and $2\delta$ (H4a) are starting values, to be fixed after
the data audit and before running the full profile. Every configuration that
was run is reported; failed configurations go to an appendix.

## The experiments

### E1: naive recalibration (H1)

Recalibrating from observed labels without weights loses the auto-closed true
incidents, so B1 and B2 should violate clearly, more so with fewer audits.
Methods B0, B1, B2, P1 and the oracle; factors $\beta \in \{0.01, 0.02, 0.05,
0.10\}$, audit rate $\in \{0, 0.5\%, 1\%, 2\%\}$, window $\in \{6, 12, 24\}$ h.
Rejected if the binomial test fails to show violations for both B1 and B2 in
most configurations. P1 at budget 0 illustrates M3: nothing can be certified.

### E2: validity and efficiency (H2a, H2b)

P1 must stay valid everywhere; at $\beta = 0.05$ and 2% audits it should
auto-close at least half of what the oracle closes. Bounds: Hoeffding,
empirical Bernstein, betting. B3 (audit samples only, FOR certificate) is
compared with P1-FOR on the risk B3 controls. H2a is rejected if the
simultaneous lower bound exceeds $\delta$ in any configuration; H2b if the
median automation ratio is below 50% (then reported as a negative efficiency
result together with the risk-volume-budget frontier).

### E3: active audits (H3)

Neyman audits (P2) and the doubly robust proxy (P2-DR) against uniform audits
at budgets $\{0.5\%, 1\%, 2\%, 5\%\}$, for three scorer qualities (synthetic)
or three scorers (logistic, gradient boosting, rule-based on GUIDE). The full
grid also varies $\pi_{\min}/b \in \{0.25, 0.5, 0.75\}$, the floor that the
active design trades for variance (see `docs/method.md`, section 8). Rejected
if the median audit saving at equal automation is below 30% or its interval
contains 0.

### E4: drift (H4a)

Three scenarios: true-incident prevalence doubling, a new detector whose true
incidents get less informative scores, and a degraded scorer. Drifts start at
65% of the stream and are gradual (48 h ramp) or abrupt. P3 adapts its target
with step $\gamma \in \{0.1, 0.5, 1\}$; calibration memory $K \in \{1, 3, 7\}$.
Rejected if P3's deployment violation frequency exceeds $2\delta$ in most
scenarios. On GUIDE: prevalence and scorer drift are injected into the scored
table (the degraded scorer is the frozen model with its most important
features corrupted); the new detector is a table prepared with detectors
withheld from training.

### E5: tenants (H4b)

Pooled calibration (P1) against per-group certificates (P4) with
$G \in \{2, 4, 8\}$ volume groups plus a group of new tenants, with or without
density-ratio weights. All methods are evaluated on the same groups. Rejected
if P4's reduction of worst-group violations is not significant (Wilcoxon,
Holm, 5%).

### E6: label delay and noise (H4c)

Audit-delay medians of 4, 8, 24 and 48 hours on four-week synthetic streams
(GUIDE streams are extended with bootstrap copies of S3). Only matured labels
are used, so validity should hold and only automation should suffer. On GUIDE
the label definition (BenignPositive counted as positive) and the decision
time (0, 15, 60 minutes) are data-preparation factors. Rejected if P1 or P2
violates (simultaneous lower bound above $\delta$).

### E7: generality on alert-level data

E1-E3 repeated in the main configuration on alert-level data: AIT-ADS
(leave-one-scenario-out), public alert sets and SOC lab alerts, plus a
low-prevalence synthetic stream. The conclusions of E1-E3 should keep their
direction. Few true alerts per window: the budget is 5% and the memory 7
windows.

### Ablations

One factor at a time around the main configuration for P1: estimator (HT,
DR), grid size (50, 200, 1,000), window length, calibration memory, warm-up
audit rate, $\delta$ and score quality. A poor scorer must reduce automation,
never validity.

## Commands

```bash
make e3 PROFILE=full JOBS=16                 # one experiment
make full JOBS=16                            # everything, synthetic
make guide-runs PROFILE=full JOBS=16         # E1-E6 on the GUIDE table
python -m autoclose.experiments.run --exp e3 --table data/processed/guide_scored_rule.parquet
python -m autoclose.experiments.run --exp e1 --set settings.delta=0.05 --streams 50
make report
```

`--set key=value` overrides any setting (`settings.*`, `data.*`); grid factors
use the same keys, with `@m1,m2` to restrict a factor to some methods and
`a+b` to vary two keys together.
