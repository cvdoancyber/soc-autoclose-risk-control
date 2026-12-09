# Notebooks

Notebooks are for exploration and illustration only; every result reported in
the thesis comes from `scripts/` and `configs/` (see `docs/reproducibility.md`).

* `01_synthetic_walkthrough.ipynb`: one synthetic stream, naive versus
  certified recalibration, risk and automation per window.

Suggested additions once GUIDE is prepared: a data audit of the incident table
(time range, incidents per day, per tenant and per detector, label rates,
fields that may leak the verdict) and the scorer report (AUROC, AUPRC,
calibration, FNR curve against the threshold).
