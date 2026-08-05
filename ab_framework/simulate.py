"""Generate synthetic experiment data for demos and tests.

Nothing here uses real or proprietary data; every dataset is randomly generated.
"""
import numpy as np


def simulate_experiment(n_control=5000, n_treatment=5000, baseline=100.0,
                        true_effect=2.0, noise_sd=20.0, covariate_corr=0.6, seed=42):
    """Simulate an experiment with a pre-experiment covariate correlated to the outcome.

    true_effect is the additive lift applied to the treatment group. The returned
    pre-period covariate is what CUPED uses to reduce variance.
    """
    rng = np.random.default_rng(seed)

    def _group(n, effect):
        pre = rng.normal(baseline, noise_sd, n)
        correlated = covariate_corr * (pre - baseline)
        resid = rng.normal(0, noise_sd * np.sqrt(1 - covariate_corr ** 2), n)
        y = baseline + correlated + resid + effect
        return y, pre

    y_c, x_c = _group(n_control, 0.0)
    y_t, x_t = _group(n_treatment, true_effect)
    return {"control": y_c, "treatment": y_t,
            "control_pre": x_c, "treatment_pre": x_t,
            "true_effect": true_effect}
