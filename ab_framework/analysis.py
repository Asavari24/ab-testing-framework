"""Primary-metric analysis: Welch's t-test, effect size, and confidence interval."""
import numpy as np
from scipy import stats


def welch_ttest(control, treatment, alpha=0.05):
    """Two-sample Welch's t-test with Cohen's d and a (1-alpha) CI on the mean diff."""
    control = np.asarray(control, dtype=float)
    treatment = np.asarray(treatment, dtype=float)
    t_stat, p_value = stats.ttest_ind(treatment, control, equal_var=False)

    mean_c, mean_t = control.mean(), treatment.mean()
    diff = mean_t - mean_c

    vc, vt = control.var(ddof=1), treatment.var(ddof=1)
    nc, nt = len(control), len(treatment)
    se = np.sqrt(vc / nc + vt / nt)
    dof = (vc / nc + vt / nt) ** 2 / (
        (vc / nc) ** 2 / (nc - 1) + (vt / nt) ** 2 / (nt - 1))
    tcrit = stats.t.ppf(1 - alpha / 2, dof)
    ci = (diff - tcrit * se, diff + tcrit * se)

    pooled_sd = np.sqrt(((nc - 1) * vc + (nt - 1) * vt) / (nc + nt - 2))
    cohens_d = diff / pooled_sd if pooled_sd > 0 else 0.0
    rel_lift = diff / mean_c if mean_c != 0 else float("nan")

    return {
        "mean_control": float(mean_c),
        "mean_treatment": float(mean_t),
        "abs_diff": float(diff),
        "rel_lift": float(rel_lift),
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "ci95": (float(ci[0]), float(ci[1])),
        "cohens_d": float(cohens_d),
        "significant": bool(p_value < alpha),
    }
