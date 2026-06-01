"""sim_python.analysis — post-hoc analysis modules.

Currently:
- `epsilon_decomposition`: ε three-decomposition (accompanying paper, Sec. 4.2).
- `no_accumulation`: N8 geometric-series helpers (accompanying paper, Sec. 3.5).
- `banach_fit`: contraction-rate fit for the corridor fixed point
  (accompanying paper, Sec. 3.6).
- `long_run_rate`: long-run failure-rate helpers (accompanying paper, Sec. 3.7).
"""

from sim_python.analysis.epsilon_decomposition import (
    decompose_epsilon,
    epsilon_cover_bound,
    epsilon_trans_closed_form,
)
from sim_python.analysis.no_accumulation import (
    decay_3_bound,
    decay_lambda_bound,
    geometric_series_sum,
)
from sim_python.analysis.banach_fit import (
    fit_contraction_rate,
    fit_contraction_summary,
)
from sim_python.analysis.long_run_rate import (
    compute_rho_fail,
    bound_rho_fail,
    variance_decay_rate,
    bernoulli_degeneration,
    renewal_three_step,
)

__all__ = [
    "decompose_epsilon",
    "epsilon_trans_closed_form",
    "epsilon_cover_bound",
    "geometric_series_sum",
    "decay_3_bound",
    "decay_lambda_bound",
    "fit_contraction_rate",
    "fit_contraction_summary",
    "compute_rho_fail",
    "bound_rho_fail",
    "variance_decay_rate",
    "bernoulli_degeneration",
    "renewal_three_step",
]
