"""Power analysis and sample-size planning for two-sample experiments."""
from __future__ import annotations
import math
from scipy import stats


def required_sample_size(baseline_mean, baseline_std, mde_abs,
                         alpha=0.05, power=0.80, ratio=1.0):
    """Sample size per group for a two-sample test of means.

    Normal approximation:
        n_control = (z_{1-alpha/2} + z_{power})^2 * (var + var/ratio) / mde^2
    ratio = n_treatment / n_control.
    """
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    var = baseline_std ** 2
    n_control = (z_alpha + z_beta) ** 2 * (var + var / ratio) / (mde_abs ** 2)
    n_control = math.ceil(n_control)
    n_treatment = math.ceil(n_control * ratio)
    return {"n_control": n_control, "n_treatment": n_treatment,
            "total": n_control + n_treatment}


def observed_power(effect_abs, std, n_per_group, alpha=0.05):
    """Post-hoc (achieved) power for a two-sample test."""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    se = std * math.sqrt(2.0 / n_per_group)
    ncp = effect_abs / se
    return float(1 - stats.norm.cdf(z_alpha - ncp) + stats.norm.cdf(-z_alpha - ncp))
