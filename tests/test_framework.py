"""Basic correctness tests. Run:  python -m pytest -q"""
from ab_framework import (required_sample_size, srm_check, welch_ttest,
                          apply_cuped, check_guardrail, decide, simulate_experiment)


def test_sample_size_positive():
    plan = required_sample_size(100, 20, 2.0)
    assert plan["n_control"] > 0
    assert plan["total"] == plan["n_control"] + plan["n_treatment"]


def test_srm_balanced_passes():
    assert srm_check([5000, 5000])["srm_detected"] is False


def test_srm_imbalanced_flags():
    assert srm_check([5200, 4800])["srm_detected"] is True


def test_welch_detects_true_effect():
    data = simulate_experiment(true_effect=5.0, seed=1)
    res = welch_ttest(data["control"], data["treatment"])
    assert res["significant"] and res["abs_diff"] > 0


def test_welch_null_effect_usually_not_significant():
    data = simulate_experiment(true_effect=0.0, seed=11)
    res = welch_ttest(data["control"], data["treatment"])
    assert res["p_value"] > 0.01


def test_cuped_reduces_variance():
    data = simulate_experiment(covariate_corr=0.7, seed=2)
    _, stats_ = apply_cuped(data["treatment"], data["treatment_pre"])
    assert stats_["variance_reduction"] > 0


def test_guardrail_flags_real_regression():
    import numpy as np
    rng = np.random.default_rng(0)
    control = rng.normal(200, 20, 4000)
    treatment = rng.normal(230, 20, 4000)  # clearly worse
    g = check_guardrail(control, treatment, direction="increase_is_bad", tolerance=0.01)
    assert g["breached"] is True


def test_decision_ships_on_clean_positive():
    data = simulate_experiment(true_effect=5.0, seed=3)
    primary = welch_ttest(data["control"], data["treatment"])
    srm = srm_check([len(data["control"]), len(data["treatment"])])
    assert decide(primary, [], srm)["ship"] is True
