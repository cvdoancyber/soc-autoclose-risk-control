# Data

Every source is turned into one canonical table, one row per decision unit
(an incident for GUIDE, an alert for alert-level data), which the simulator
replays. Raw data are never committed; scripts download or read them and
rebuild the tables.

## Canonical table

| Column | Meaning |
|---|---|
| `t` | decision time in hours from the start of the data |
| `org` | tenant (organisation; scenario for AIT-ADS) |
| `phase` | `S1` history, `S2` warm-up, `S3` evaluation |
| `y` | verdict, 1 = true incident (hidden from calibrators) |
| `s`, `m` | score and calibrated probability, added by `autoclose.scorers.train` |
| `s_degraded`, `m_degraded` | output of the same model with its most important features corrupted (scorer drift) |
| `heldout` | tenant held out of training (new tenants, E5) |
| features | label-free numeric columns used by the scorers |

Synthetic streams add `pi1` (true-incident probability) and `comp` (score
component), which give the exact risk of any threshold.

## GUIDE

GUIDE (Freitas et al., 2024; Kaggle dataset
`Microsoft/microsoft-security-incident-prediction`) has about 13 million
pieces of evidence, 1.6 million alerts and 1 million incidents from about
6,100 organisations, with triage labels given by the organisations' analysts.

```bash
bash scripts/download_guide.sh          # needs the Kaggle CLI and an API token
bash scripts/prepare_guide.sh           # NROWS=200000 for a trial on the first rows
VARIANTS=1 bash scripts/prepare_guide.sh   # adds the E6 sensitivity tables
```

`autoclose.data.guide` (`--train GUIDE_Train.csv --out ...`) builds the
incident table:

* **Unit and label.** One row per `(OrgId, IncidentId)`. `y = 1` for
  TruePositive; BenignPositive and FalsePositive give 0
  (`--bp-as-positive` counts BenignPositive as 1, for E6). An incident's grade
  is the majority grade of its evidence rows.
* **Decision time.** `t_dec` = first evidence time + Δ, Δ = 15 minutes by
  default (`--delta-minutes`, 0 and 60 for E6). Features use only evidence
  with `Timestamp <= t_dec`.
* **Leakage rules.** `IncidentGrade` is the label; `ActionGrouped` and
  `ActionGranular` describe what analysts did after triage. None of them is a
  feature. Verdict-like columns (`LastVerdict`, `SuspicionLevel`) are not read,
  since it is not documented when they become known. Identifiers are never
  features.
* **Features.** Counts within the incident up to `t_dec` (evidence, alerts,
  detectors, categories, entity types), counts of the most frequent categories, entity
  types, evidence roles and ATT&CK techniques (vocabularies chosen on S1),
  hour of day, day of week, the tenant's incident volume in the previous 24
  hours, and history rates: smoothed true-positive rates of the tenant and of
  the incident's detectors, learned on S1 labels only and out of fold (time
  blocks) for S1 incidents themselves.
* **Phases.** S1 = first 40% of incidents in time, S2 = next 10%, S3 = last
  50%. The given train/test split of GUIDE is not used for the closed loop.
* **Held-out tenants.** 20% of organisations (`--heldout-frac`) never train
  the scorer; E5 replays them as tenants that join in S3, other experiments
  exclude them.
* **New detector (E4).** `--holdout-detector-frac 0.2` removes from S1 and S2
  the incidents whose main detector belongs to a random set covering about
  20% of incidents, so the scorer and the history rates never see those
  detectors; they appear in S3.
* **Metadata.** `<table>_meta.json` records the options, sizes, label rates
  and the feature list.

### Scorers

`python -m autoclose.scorers.train --table ... --scorer {logistic,gbm,rule}`
fits on S1 (held-out tenants excluded): the first 80% in time trains the model,
the last 20% fits an isotonic (or Platt) map from `s` to `m`. The rule-based
scorer is the highest history true-positive rate among the incident's
detectors. The report (`*_report.json`) gives AUROC, AUPRC, Brier score and
expected calibration error on S2, and the AUROC of the degraded scorer.
`s_degraded`/`m_degraded` come from permuting the three features with the
largest permutation importance on the calibration part of S1. A suspiciously
high AUROC, or a large drop between a random and a time split, is the first
sign of leakage.

## Replicate streams and controlled changes

`autoclose.experiments.run` builds each replicate stream from a scored table:

* **Tenant bootstrap.** Organisations are resampled with replacement, each
  keeping its own timeline; copies get distinct identifiers.
* **Drift injection** (`data.drift`, E4): `{type: prevalence, at, factor}`
  subsamples benign incidents after the change point so that the share of true
  incidents is multiplied by `factor`; `{type: scorer, at, q}` replaces `s` and
  `m` by their degraded versions for a share `q` of incidents after the change
  point (uniform noise if the table has no degraded columns). `at` is a share
  of the S3 time range.
* **Extension** (`data.extend`, E6): appends bootstrap copies of S3 shifted in
  time, so that long label delays still leave windows to calibrate on.

## Alert-level data (E7)

`python -m autoclose.data.prepare_alerts` builds the same table with an alert
as the unit; vocabularies of rule identifiers, groups and sources are chosen
on S1, plus the rule level, the number of alerts of the same rule in the
previous hour and the hour of day.

* **AIT-ADS** (AIT Alert Data Set, Zenodo record 8263181): Wazuh and Suricata
  alerts from eight multi-step attack scenarios. Labels come from attack time
  windows: prepare a CSV `scenario,start,end` (one row per attack step) from
  the data set's documentation. Each scenario is a tenant;
  `--holdout-scenario <name>` gives a leave-one-scenario-out split (the other
  scenarios are history, the held-out one is split in time into warm-up and
  evaluation).
* **Public alert sets** in JSON lines: `alert-set --alerts ... --field
  time=<path> --field label=<path> --field rule_id=<path>` maps dotted paths to
  columns.
* **SOC lab**: alerts (Wazuh format by default) labeled by joining an attack
  execution log (time, host, technique) on host and a time window around each
  executed technique (1 minute before to 30 minutes after).

Alert data cover days rather than weeks: use shorter windows
(`--set settings.window_hours=6`) and the larger budget of `e7.yaml`.

## Synthetic streams

`autoclose.data.synthetic` draws streams whose risk is known exactly: Poisson
arrivals with a daily cycle, tenants with Zipf volumes and their own
prevalence, scores from Beta distributions given the label (presets `good`,
`medium`, `poor`), and `m` equal to the Bayes posterior of the pre-drift model.
Drifts: prevalence doubling, a new detector (a share of true incidents with
less informative scores) and a degraded scorer (scores partly replaced by
noise), abrupt or with a linear ramp (`drift_ramp_hours`). Tenants that only
appear in S3 (`new_tenant_fraction`) have a shifted prevalence. The exact FNR
and FOR of any per-incident thresholds come from the Beta distribution
functions (`SyntheticRiskModel`).
