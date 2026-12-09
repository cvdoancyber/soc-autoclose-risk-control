"""Risk-controlled automatic alert closing for Security Operations Centers.

The package chooses the auto-close threshold of a triage scorer so that the
false negative rate (the share of true incidents that are closed without an
analyst looking at them) stays below a target ``beta`` with probability at
least ``1 - delta``, even though labels are only observed for escalated
incidents and for closed incidents that are randomly audited by design.

Subpackages
-----------
calib        estimators, confidence bounds, threshold selection, ACI, Mondrian
sim          closed-loop simulator (stream, policy, audits, label delays, capacity)
data         GUIDE, AIT-ADS, alert sets, SOC lab loaders and a synthetic generator
features     time-constrained features
scorers      logistic, gradient boosting and rule-based scorers with calibration
eval         metrics, statistical tests and plots
experiments  experiment registry (E1-E7) and command line runner
"""

__version__ = "0.1.0"
