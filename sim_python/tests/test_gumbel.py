"""Gumbel sigmoid pytest cases (G1, G2, G3).

- **G1** ``test_gumbel_50_cross_analytic`` — pure analytic unit test on
  ``gumbel_sigmoid`` + ``crossing_50_analytic`` (no MC, no fixtures).
- **G2** ``test_gumbel_sigmoid_fit_R2_smoke`` — smoke-tier ``R² ≥ 0.70``
  over 5 Δ₃ points × 5 seeds at K=500 with ``ball_radius_sq=0.25``
  (small-ball method). Full sweep validates ``R² ≥ 0.85``.
- **G3** ``test_finite_K_correction_monotone`` — bounded-sanity finite-K
  check at Δ₃=0.367 (analytic 50%-cross); success rates at K=200 vs
  K=1000 should differ by ≤ 0.30. Full sweep validates monotone trend
  Δ₃_50%(K) → 0.367 as K↑.

Theory cites (accompanying paper, Sec. 3.3/4.2):

- Boxed Gumbel double-exponential
  ``P_succ(Δ_3) = 1 − exp(−exp(−A·Δ_3 + B))`` and the analytic 50%-cross
  ``Δ_3 = ln(1/ln 2) ≈ 0.36651`` (independently verified PDF cross-check).
- C3 tight near-necessary + Gumbel sigmoid expectation.
- Small-ball method (``ball_radius_sq = 0.25``, Σ_scale = 0.05).

Slow tests (G2, G3) call ``simulate_gumbel_crossing`` over multiple Δ₃ ×
seeds; mark with ``@pytest.mark.slow`` and ``@pytest.mark.theory`` per
``conftest.py`` registration.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.optimize import curve_fit

from theory.gumbel import crossing_50_analytic, gumbel_sigmoid
from sim_python.scenarios.gumbel_crossing import simulate_gumbel_crossing


# ---------------------------------------------------------------------------
# Anchor dict (loaded once at module import; mirrors test_c3.py pattern).
# ``nominal_anchor.yaml``'s ``Sigma_diag = [0.025, 0.025]`` is post-scale; we
# use ``[0.05, 0.05]`` as the pre-scale base so the per-row ``Sigma_scale``
# multiplier matches the production sweep YAML shape
# (``mppi_base.Sigma_diag_base = [0.05, 0.05]``).
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ANCHOR_YAML = _REPO_ROOT / "sim_python" / "configs" / "nominal_anchor.yaml"
with _ANCHOR_YAML.open("r") as fh:
    NOMINAL_ANCHOR = yaml.safe_load(fh)

ANCHOR_DICT_FOR_TESTS = {
    "lambda": float(NOMINAL_ANCHOR["lambda"]),
    "Sigma_scale": 1.0,
    "K": int(NOMINAL_ANCHOR["K"]),
    "H": int(NOMINAL_ANCHOR["H"]),
    "mppi_base": {
        "Sigma_diag_base": [0.05, 0.05],
        "rollout_dt": float(NOMINAL_ANCHOR["rollout_dt"]),
        "cost_w": dict(NOMINAL_ANCHOR["cost_w"]),
    },
}


# ---------------------------------------------------------------------------
# G1 — analytic 50%-cross.
# ---------------------------------------------------------------------------


@pytest.mark.theory
def test_gumbel_50_cross_analytic():
    """G1: ``gumbel_sigmoid(ln(1/ln 2), A=1, B=0) ≈ 0.5 ± 1e-4`` and
    ``crossing_50_analytic(1, 0) == ln(1/ln 2) ± 1e-12``.

    Theory cite: accompanying paper Sec. 3.3/4.2, boxed Gumbel;
    independently verified PDF cross-check 0.36651.
    """
    delta_50 = math.log(1.0 / math.log(2.0))  # ≈ 0.36651
    p = gumbel_sigmoid(delta_50, A=1.0, B=0.0)
    assert abs(p - 0.5) < 1e-4, (
        f"Gumbel sigmoid at analytic 50%-cross got {p}, expected 0.5"
    )

    cross = crossing_50_analytic(A=1.0, B=0.0)
    assert abs(cross - delta_50) < 1e-12, (
        f"crossing_50_analytic(1,0) returned {cross}, expected {delta_50}"
    )


# ---------------------------------------------------------------------------
# G2 — smoke-tier Gumbel sigmoid R² fit (sweep validates strict ≥ 0.85).
# ---------------------------------------------------------------------------


@pytest.mark.theory
@pytest.mark.slow
def test_gumbel_sigmoid_fit_R2_smoke(phi_auv):
    """G2: smoke-tier ``R² ≥ 0.70`` over 5 Δ₃ points × 5 seeds at K=500
    with ``ball_radius_sq=0.25`` (small-ball method).

    The full sweep (210 rows) validates the strict ``R² ≥ 0.85``
    acceptance.

    Theory cite: accompanying paper Sec. 3.3/4.2, boxed Gumbel sigmoid.
    """
    delta3_grid = np.array([-0.3, 0.0, 0.367, 0.7, 1.5])
    K = 500
    n_seeds = 5
    Sigma_scale_smoke = 0.05  # keeps Δ₃ → κ inversion below C1 wall

    success_rates = []
    for d3 in delta3_grid:
        successes = 0
        for seed_idx in range(n_seeds):
            seed = 42 + 1000 * seed_idx
            r = simulate_gumbel_crossing(
                Delta_3_target=float(d3),
                K=K,
                u_target=1.5,
                seed=int(seed),
                phi_auv=phi_auv,
                anchor_dict=ANCHOR_DICT_FOR_TESTS,
                Sigma_scale=Sigma_scale_smoke,
                ball_radius_sq=0.25,
            )
            if r.get("c1_wall_violated", False):
                continue
            successes += int(bool(r.get("success_flag", False)))
        success_rates.append(successes / float(n_seeds))
    success_rates = np.array(success_rates, dtype=np.float64)

    def gumbel_fn(d, A, B):
        return 1.0 - np.exp(-np.exp(-A * d + B))

    popt, _ = curve_fit(gumbel_fn, delta3_grid, success_rates, p0=[1.0, 0.0])
    fitted = gumbel_fn(delta3_grid, *popt)
    ss_res = float(np.sum((success_rates - fitted) ** 2))
    ss_tot = float(np.sum((success_rates - success_rates.mean()) ** 2))
    R2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    assert R2 >= 0.70, (
        f"smoke-tier Gumbel R²={R2:.3f} < 0.70 over "
        f"{delta3_grid.tolist()}; success_rates={success_rates.tolist()}"
    )


# ---------------------------------------------------------------------------
# G3 — finite-K bounded-sanity (sweep validates monotone trend → 0.367).
# ---------------------------------------------------------------------------


@pytest.mark.theory
@pytest.mark.slow
def test_finite_K_correction_monotone(phi_auv):
    """G3: at Δ₃=0.367 (analytic 50%-cross), success rate at K=200 and
    K=1000 should differ by ≤ 0.30 (bounded sanity).

    The full sweep (K ∈ {200, 500, 1000}) validates the strict monotone
    trend Δ₃_50%(K) → 0.367 as K↑.

    Theory cite: accompanying paper Sec. 3.3/4.2, K→∞ limit + ``theory.gumbel``
    ``finite_K_correction`` heuristic.
    """
    Sigma_scale_smoke = 0.05  # mirrors G2 anchor
    rates = {}
    for K in (200, 1000):
        successes = 0
        n_used = 0
        for seed_idx in range(10):
            seed = 42 + 1000 * seed_idx
            r = simulate_gumbel_crossing(
                Delta_3_target=0.367,
                K=K,
                u_target=1.5,
                seed=int(seed),
                phi_auv=phi_auv,
                anchor_dict=ANCHOR_DICT_FOR_TESTS,
                Sigma_scale=Sigma_scale_smoke,
                ball_radius_sq=0.25,
            )
            if r.get("c1_wall_violated", False):
                continue
            n_used += 1
            successes += int(bool(r.get("success_flag", False)))
        rates[K] = (successes / float(n_used)) if n_used > 0 else float("nan")

    assert all(np.isfinite(v) for v in rates.values()), (
        f"finite-K sanity requires usable seeds at both K; got {rates}"
    )
    assert abs(rates[200] - rates[1000]) <= 0.30, (
        f"finite-K success rates should be bounded: "
        f"K=200 → {rates[200]:.2f}, K=1000 → {rates[1000]:.2f}"
    )
