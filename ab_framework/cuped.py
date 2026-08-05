"""CUPED variance reduction using a pre-experiment covariate."""
import numpy as np


def apply_cuped(y, x):
    """Return CUPED-adjusted outcomes and diagnostics.

    y: outcome measured during the experiment.
    x: pre-experiment covariate, independent of assignment.
        theta = cov(y, x) / var(x)
        y_cuped = y - theta * (x - mean(x))
    Expected variance reduction is corr(y, x)^2.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    theta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    y_cuped = y - theta * (x - x.mean())
    var_reduction = 1 - (np.var(y_cuped, ddof=1) / np.var(y, ddof=1))
    return y_cuped, {"theta": float(theta), "variance_reduction": float(var_reduction)}
