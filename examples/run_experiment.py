"""End-to-end demonstration of the A/B testing framework on simulated data.

Run:  python examples/run_experiment.py
"""
import numpy as np
from ab_framework import (
    required_sample_size, observed_power, srm_check, welch_ttest,
    apply_cuped, check_guardrail, decide, simulate_experiment,
)


def _fmt(d):
    return {k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in d.items() if k != "ci95"}


def main():
    print("=" * 60)
    print("A/B TESTING FRAMEWORK  |  end-to-end demo (simulated data)")
    print("=" * 60)

    # 1. Plan the experiment
    plan = required_sample_size(baseline_mean=100, baseline_std=20,
                                mde_abs=2.0, alpha=0.05, power=0.80)
    print("\n[1] Sample-size plan (MDE=2.0, alpha=0.05, power=0.80):")
    print("   ", plan)

    # 2. Simulate data with a true +2.0 effect and a correlated pre-covariate
    data = simulate_experiment(n_control=plan["n_control"],
                               n_treatment=plan["n_treatment"],
                               baseline=100, true_effect=2.0,
                               covariate_corr=0.6, seed=7)

    # 3. Sample Ratio Mismatch check
    srm = srm_check([len(data["control"]), len(data["treatment"])])
    print("\n[2] SRM check:", srm)

    # 4. Primary metric on raw outcomes
    primary = welch_ttest(data["control"], data["treatment"])
    print("\n[3] Primary metric (raw Welch's t-test):")
    print("   ", _fmt(primary))
    print("    achieved power:",
          round(observed_power(primary["abs_diff"], 20, plan["n_control"]), 3))

    # 5. CUPED variance reduction, then re-test
    yc, sc = apply_cuped(data["control"], data["control_pre"])
    yt, _ = apply_cuped(data["treatment"], data["treatment_pre"])
    primary_cuped = welch_ttest(yc, yt)
    print(f"\n[4] CUPED variance reduction: {sc['variance_reduction']:.1%}")
    print("    Primary metric (CUPED-adjusted):")
    print("   ", _fmt(primary_cuped))

    # 6. Guardrail metric (e.g., latency that must not increase)
    rng = np.random.default_rng(1)
    g_control = rng.normal(200, 30, len(data["control"]))
    g_treatment = rng.normal(200, 30, len(data["treatment"]))
    guardrail = check_guardrail(g_control, g_treatment,
                                direction="increase_is_bad", tolerance=0.01)
    print("\n[5] Guardrail (latency, increase_is_bad):",
          "BREACHED" if guardrail["breached"] else "ok")

    # 7. Decision
    decision = decide(primary_cuped, [guardrail], srm)
    print("\n[6] DECISION:", "SHIP" if decision["ship"] else "DO NOT SHIP")
    for r in decision["reasons"]:
        print("     -", r)
    print()


if __name__ == "__main__":
    main()
