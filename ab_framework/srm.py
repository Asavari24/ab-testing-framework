"""Sample Ratio Mismatch (SRM) detection via a chi-squared goodness-of-fit test."""
from scipy import stats


def srm_check(counts, expected_ratios=None, alpha=0.001):
    """Test whether the observed allocation matches the intended split.

    counts: observed unit counts per variant.
    expected_ratios: intended proportions (defaults to an equal split).
    alpha: SRM is flagged at a strict threshold (0.001 is common).
    """
    total = sum(counts)
    k = len(counts)
    if expected_ratios is None:
        expected_ratios = [1.0 / k] * k
    expected = [total * r for r in expected_ratios]
    chi2, p = stats.chisquare(f_obs=list(counts), f_exp=expected)
    return {"chi2": float(chi2), "p_value": float(p), "srm_detected": bool(p < alpha)}
