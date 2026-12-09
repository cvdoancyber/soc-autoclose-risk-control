"""Density-ratio weights for covariate shift between tenants."""

from __future__ import annotations

import numpy as np


def density_ratio_weights(
    source: np.ndarray,
    target: np.ndarray,
    w_max: float = 20.0,
    C: float = 1.0,
) -> np.ndarray:
    """Estimate ``w(x) = dP_target / dP_source`` at the source points.

    A logistic domain classifier separates source from target covariates; the
    odds, rescaled by the sample sizes, estimate the density ratio. Weights are
    clipped to ``[0, w_max]`` so that weighted terms stay bounded.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    xs = np.asarray(source, dtype=float)
    xt = np.asarray(target, dtype=float)
    if xs.ndim == 1:
        xs = xs[:, None]
    if xt.ndim == 1:
        xt = xt[:, None]
    ns, nt = xs.shape[0], xt.shape[0]
    if ns == 0 or nt == 0:
        return np.ones(ns)
    x = np.vstack([xs, xt])
    d = np.r_[np.zeros(ns), np.ones(nt)]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
    clf.fit(x, d)
    prob = np.clip(clf.predict_proba(xs)[:, 1], 1e-6, 1 - 1e-6)
    w = prob / (1 - prob) * (ns / nt)
    return np.clip(w, 0.0, w_max)
