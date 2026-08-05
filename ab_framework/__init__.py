"""A lightweight, from-scratch A/B testing framework (runs on simulated data)."""
from .power import required_sample_size, observed_power
from .srm import srm_check
from .analysis import welch_ttest
from .cuped import apply_cuped
from .guardrails import check_guardrail
from .decision import decide
from .simulate import simulate_experiment

__all__ = [
    "required_sample_size", "observed_power", "srm_check", "welch_ttest",
    "apply_cuped", "check_guardrail", "decide", "simulate_experiment",
]
__version__ = "0.1.0"
