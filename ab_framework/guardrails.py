"""Guardrail-metric checks: flag treatment metrics that degrade beyond tolerance."""
from .analysis import welch_ttest


def check_guardrail(control, treatment, direction="increase_is_bad",
                    alpha=0.05, tolerance=0.0):
    """Flag a guardrail breach.

    direction:
        'increase_is_bad' -> breach if treatment is significantly higher
                             (e.g., latency, error rate)
        'decrease_is_bad' -> breach if treatment is significantly lower
                             (e.g., retention, engagement)
    tolerance: allowed relative movement before flagging (0.01 = 1%).
    """
    res = welch_ttest(control, treatment, alpha=alpha)
    lift = res["rel_lift"]
    breached = False
    if direction == "increase_is_bad":
        breached = res["significant"] and lift > tolerance
    elif direction == "decrease_is_bad":
        breached = res["significant"] and lift < -tolerance
    res.update({"direction": direction, "tolerance": tolerance, "breached": bool(breached)})
    return res
