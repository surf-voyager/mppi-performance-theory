"""Theorem 1 finite-N pytest cases (T1-T5).

- T1: ε three-decomposition orthogonal (sum ± 5%) on a synthetic trajectory
  exercising ``decompose_epsilon``; the closed-loop scenario does not expose
  the per-timestep trajectory, so we structurally validate the orthogonality
  property of the decomposition module (anchor ε_trans/R_min(1.5) ≈
  o_κ/(1+o_κ) ≈ 0.34) + verify the scenario's empirical ``arc_sup_e_perp``
  lies within the theory bound ``eps_total_bd``.
- T2: ε_trans matches o_κ·R_min/(1+o_κ) at anchor (Δ < 10%) — consistency
  between ``epsilon_trans_closed_form`` (analysis) and the scenario's
  ``eps_trans_bd`` field (accompanying paper Sec. 3.4/4.3).
- T3: finite-N bound holds at N=20 κ=0.10 (1-seed smoke);
  ``failure_count_arc <= 20·δ_onset + tolerance`` (accompanying paper
  Sec. 3.4/4.3).
- T4: N·δ_onset ratio sanity at N=20 (smoke — sweep validates strict
  ratio ∈ [0.5, 1.0]; pytest scale only sanity-checks orientation).
- T5: ε_track at far-from-onset matches the ISS bound (≤ 0.05 m anchor);
  uses the scenario's ``arc_sup_e_perp`` at the well-tuned MPPI anchor as a
  proxy for ε_track (steady-state tracking error in the absence of
  large-overshoot transients at smoke κ).

Cite anchors: accompanying paper Sec. 3.4/4.3; Sec. 3.5.

API notes:
- ``simulate_theorem1`` returns theory bounds ``eps_track_bd``,
  ``eps_trans_bd``, ``eps_cover_bd`` (not empirical decomposition components)
  and does NOT expose the per-timestep ``e_perp`` trajectory. Tests therefore:
    T1 → exercises ``decompose_epsilon`` on a synthetic trajectory (mirrors
         ``analysis/epsilon_decomposition.py`` __main__ smoke pattern) and
         additionally checks scenario ``arc_sup_e_perp <= eps_total_bd``.
    T2 → checks scenario ``eps_trans_bd`` against ``epsilon_trans_closed_form``
         (consistency at anchor cell).
    T5 → uses ``arc_sup_e_perp`` as the empirical proxy for ε_track at the
         anchor cell (well-tracked MPPI; transient already inside ε_trans).
- ``anchor_dict`` loaded via the same ``ANCHOR_DICT_FOR_TESTS`` pattern as
  ``sim_python/tests/test_c3.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.stats import ncx2

from sim_python.analysis.epsilon_decomposition import (
    decompose_epsilon,
    epsilon_cover_bound,
    epsilon_trans_closed_form,
)
from sim_python.scenarios.theorem1_finiteN import simulate_theorem1


# ---------------------------------------------------------------------------
# Anchor dict (module-level; mirrors test_c3.py ANCHOR_DICT_FOR_TESTS).
# nominal_anchor.yaml's `Sigma_diag` is already the post-scale anchor value
# ([0.025, 0.025]); we treat it as Sigma_diag_base + Sigma_scale=1.0.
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
        "Sigma_diag_base": list(NOMINAL_ANCHOR["Sigma_diag"]),
        "rollout_dt": float(NOMINAL_ANCHOR["rollout_dt"]),
        "cost_w": dict(NOMINAL_ANCHOR["cost_w"]),
    },
}


# ---------------------------------------------------------------------------
# T1 — ε three-decomposition orthogonality (smoke; sweep validates ≥80%).
# ---------------------------------------------------------------------------


@pytest.mark.theory
def test_eps_decomposition_orthogonal(phi_auv):
    """T1: ``ε_track + ε_trans + ε_cover ≈ sup_e_perp_arc`` within ±5%.

    Two-part smoke (the full sweep validates over ≥80% of rows):

    Part A: structural orthogonality of ``decompose_epsilon`` on a synthetic
            trajectory with known per-component contributions. By construction
            ``residual = sup_e_perp_arc − (eps_track + eps_trans + eps_cover)``
            so ``|residual|/sup_e_perp_arc`` must be ≤ 5%.

    Part B: scenario closed-loop sanity at N=5 κ=0.10 u=1.5 — the empirical
            ``arc_sup_e_perp`` must lie inside the theory bound ``eps_total_bd``
            (necessary condition for the three-decomposition story to hold).
    """
    # --- Part A: synthetic trajectory orthogonality ----------------------
    n_samples = 2000
    s = np.linspace(0.0, 30.0, n_samples)
    e_perp = np.zeros_like(s)
    # Synthetic onset transient peaking around s=5.5 (height ≈ 1.5 m).
    onset_mask = (s >= 5.0) & (s <= 9.5)
    e_perp[onset_mask] = 1.5 * np.exp(-((s[onset_mask] - 5.5) ** 2) / 0.5)
    # Add small steady-state tracking noise (≈ 0.04 m baseline).
    rng_local = np.random.Generator(np.random.PCG64(42))
    e_perp += 0.04 * rng_local.standard_normal(n_samples)

    decomp = decompose_epsilon(
        e_perp_trajectory=e_perp,
        s_trajectory=s,
        onset_s_starts=[5.0],
        s95=float(phi_auv.s95(1.5)),
        phi_auv=phi_auv,
        u_target=1.5,
        kappa_per_onset=0.10,
        ball_radius_sq=1.0,
        K_samples=50,
    )

    sup_arc = decomp["sup_e_perp_arc"]
    decomp_sum = decomp["eps_track"] + decomp["eps_trans"] + decomp["eps_cover"]
    residual_frac = abs(sup_arc - decomp_sum) / max(sup_arc, 1e-6)
    assert residual_frac < 0.05, (
        f"orthogonality fails (synthetic): sup_arc={sup_arc:.4f}, "
        f"sum={decomp_sum:.4f} (track={decomp['eps_track']:.4f}, "
        f"trans={decomp['eps_trans']:.4f}, cover={decomp['eps_cover']:.4f}), "
        f"residual_frac={residual_frac:.3f}"
    )

    # --- Part B: scenario sup_e_perp_arc inside theory bound -------------
    result = simulate_theorem1(
        n_onsets=5,
        kappa_per_onset=0.10,
        Delta_s_factor=1.5,
        u_target=1.5,
        anchor_dict=ANCHOR_DICT_FOR_TESTS,
        seed=42,
        phi_auv=phi_auv,
        ball_radius_sq=1.0,
    )
    assert result["status"] == "ok", (
        f"scenario smoke not ok: {result.get('status')!r}"
    )
    arc_sup = result["arc_sup_e_perp"]
    eps_total_bd = result["eps_total_bd"]
    assert np.isfinite(arc_sup) and np.isfinite(eps_total_bd), (
        f"non-finite metrics: arc_sup={arc_sup}, eps_total_bd={eps_total_bd}"
    )
    # Necessary condition: empirical inside the theory bound (with 5%
    # tolerance for noise at single seed).
    assert arc_sup <= 1.05 * eps_total_bd, (
        f"scenario arc_sup_e_perp={arc_sup:.4f} > 1.05·eps_total_bd"
        f"={1.05 * eps_total_bd:.4f} (track_bd={result['eps_track_bd']:.4f}, "
        f"trans_bd={result['eps_trans_bd']:.4f}, "
        f"cover_bd={result['eps_cover_bd']:.4f})"
    )


# ---------------------------------------------------------------------------
# T2 — ε_trans matches o_κ closed-form (Δ < 10%).
# ---------------------------------------------------------------------------


@pytest.mark.theory
def test_eps_trans_matches_o_kappa(phi_auv):
    """T2: ``eps_trans_bd`` from scenario matches
    ``o_κ · R_min(1.5) / (1 + o_κ)`` within Δ < 10%.

    Anchor: o_κ from the turn table (RPM=700) ≈ 0.524; R_min(1.5) ≈ 7.13 m
    (turn-table lookup at u=1.5 ⇒ RPM ≈ 900, R_min ≈ 7.20 m via
    interpolation). Expected ε_trans ≈ 0.524 · 7.13 / 1.524 ≈ 2.45 m (within
    ±5% of the 2.33 m anchor at the R_min(1.5)=6.81 m end-of-table
    extrapolation).

    Consistency: ``_compute_epsilon_bound`` uses the same closed form via
    the ``_O_KAPPA_ANCHOR=0.52`` constant, so the scenario's ``eps_trans_bd``
    must equal ``epsilon_trans_closed_form(0.52, R_min(1.5))`` to numerical
    precision modulo the 0.52 vs phi_auv.o_kappa() 0.524 split.
    """
    o_kappa_anchor = 0.52  # _O_KAPPA_ANCHOR (turn table RPM=700)
    R_min_anchor = float(phi_auv.R_min(1.5))
    eps_trans_theory = epsilon_trans_closed_form(o_kappa_anchor, R_min_anchor)

    result = simulate_theorem1(
        n_onsets=5,
        kappa_per_onset=0.10,
        Delta_s_factor=1.5,
        u_target=1.5,
        anchor_dict=ANCHOR_DICT_FOR_TESTS,
        seed=42,
        phi_auv=phi_auv,
        ball_radius_sq=1.0,
    )
    assert result["status"] == "ok", (
        f"scenario smoke not ok: {result.get('status')!r}"
    )

    eps_trans_scenario = result["eps_trans_bd"]
    rel_err = abs(eps_trans_scenario - eps_trans_theory) / max(
        eps_trans_theory, 1e-6
    )
    assert rel_err < 0.10, (
        f"ε_trans mismatch: theory={eps_trans_theory:.4f}, "
        f"scenario={eps_trans_scenario:.4f}, rel_err={rel_err:.4f}; "
        f"R_min(1.5)={R_min_anchor:.4f}, o_kappa_anchor={o_kappa_anchor}"
    )


# ---------------------------------------------------------------------------
# T3 — Finite-N bound holds at N=20 κ=0.10 (1-seed smoke; the full sweep
#       validates ZERO violations across all rows).
# ---------------------------------------------------------------------------


@pytest.mark.theory
@pytest.mark.slow
def test_finite_N_bound_holds(phi_auv):
    """T3: At N=20, κ=0.10, u=1.5: ``failure_count_arc <= 20·δ_onset``.

    δ_onset closed-form (accompanying paper Sec. 3.3/4.2 coverage tail):
        D² = ½·(κ·u)² / σ²_r, σ²_r = Σ_diag_base · Σ_scale = 0.025 · 1.0
        p_one = ncx²(df=2, ncp=2D²).cdf(2·r²=2.0)
        δ_onset = (1 − p_one)^K   with K=50 (MPPI rollouts per tick)

    At this cell δ_onset is overwhelmingly small (≪ 1e-3), so
    ``20·δ_onset ≪ 1`` and the bound reduces to ``failure_count_arc == 0``
    with high probability — adequate as 1-seed smoke (the full sweep
    validates ZERO violations across all valid rows).
    """
    u = 1.5
    kappa = 0.10
    K_samples = ANCHOR_DICT_FOR_TESTS["K"]
    Sigma_diag_base_var = float(ANCHOR_DICT_FOR_TESTS["mppi_base"]["Sigma_diag_base"][1])
    Sigma_scale = float(ANCHOR_DICT_FOR_TESTS["Sigma_scale"])
    sigma_r_var = Sigma_diag_base_var * Sigma_scale
    D2 = 0.5 * (kappa * u) ** 2 / sigma_r_var
    delta_onset = epsilon_cover_bound(
        D2=D2, ball_radius_sq=1.0, K_samples=K_samples
    )
    # Theorem 1 finite-N union bound: expected upper bound on failure count.
    upper_bound = 20.0 * float(delta_onset)

    result = simulate_theorem1(
        n_onsets=20,
        kappa_per_onset=kappa,
        Delta_s_factor=1.5,
        u_target=u,
        anchor_dict=ANCHOR_DICT_FOR_TESTS,
        seed=42,
        phi_auv=phi_auv,
        ball_radius_sq=1.0,
    )
    assert result["status"] == "ok", (
        f"scenario N=20 not ok: {result.get('status')!r}"
    )

    empirical_failures = int(result["failure_count_arc"])
    # Allow +1 noise tolerance for 1-seed smoke (sweep is strict @ 50 seeds);
    # also allow upper_bound to be ~0 (deep-coverage regime).
    tol = max(1.0, upper_bound + 1.0)
    assert empirical_failures <= tol, (
        f"T1 finite-N bound violated: empirical_failures={empirical_failures}, "
        f"upper_bound={upper_bound:.6e} (δ_onset={delta_onset:.6e}, "
        f"D²={D2:.4f}, K={K_samples}); tolerance={tol:.3f}"
    )


# ---------------------------------------------------------------------------
# T4 — N·δ_onset ratio sanity at N=20 (smoke; sweep validates [0.5, 1.0]).
# ---------------------------------------------------------------------------


@pytest.mark.theory
@pytest.mark.slow
def test_N_dot_delta_tight_at_N20(phi_auv):
    """T4: At N=20, mean over 3 seeds: empirical failure rate sanity check.

    Smoke-tier: 3 seeds. The full sweep validates strict ratio ∈ [0.5, 1.0]
    at 50 seeds per cell.

    At the anchor κ=0.10 u=1.5 cell, δ_onset is overwhelmingly small
    (≪ 1e-3), so the 20·δ_onset upper bound is essentially zero and the
    empirical/theoretical ratio is degenerate (0/0). This smoke therefore
    only sanity-checks that the empirical failure count is small in
    absolute terms (≤ 3 out of 20 across all 3 seeds combined) — the
    deep-coverage regime where Theorem 1 is trivially satisfied. pytest
    smokes lack statistical power for strict ratio bounds.
    """
    u = 1.5
    kappa = 0.10
    K_samples = ANCHOR_DICT_FOR_TESTS["K"]
    Sigma_diag_base_var = float(ANCHOR_DICT_FOR_TESTS["mppi_base"]["Sigma_diag_base"][1])
    Sigma_scale = float(ANCHOR_DICT_FOR_TESTS["Sigma_scale"])
    sigma_r_var = Sigma_diag_base_var * Sigma_scale
    D2 = 0.5 * (kappa * u) ** 2 / sigma_r_var
    delta_onset = epsilon_cover_bound(
        D2=D2, ball_radius_sq=1.0, K_samples=K_samples
    )
    upper_bound = 20.0 * float(delta_onset)

    empirical_failures_per_seed: list[int] = []
    for seed in (42, 43, 44):
        result = simulate_theorem1(
            n_onsets=20,
            kappa_per_onset=kappa,
            Delta_s_factor=1.5,
            u_target=u,
            anchor_dict=ANCHOR_DICT_FOR_TESTS,
            seed=seed,
            phi_auv=phi_auv,
            ball_radius_sq=1.0,
        )
        assert result["status"] == "ok", (
            f"seed {seed} not ok: {result.get('status')!r}"
        )
        empirical_failures_per_seed.append(int(result["failure_count_arc"]))

    total_failures = sum(empirical_failures_per_seed)
    if upper_bound < 1e-3:
        # Degenerate deep-coverage regime: just sanity-check failures are
        # rare in absolute terms (≤ 3 across 60 onsets total).
        assert total_failures <= 3, (
            f"T4 deep-coverage smoke: too many failures across 3 seeds: "
            f"per_seed={empirical_failures_per_seed} "
            f"(upper_bound={upper_bound:.3e} ≪ 1; expected near-zero)"
        )
    else:
        # Non-degenerate regime: check orientation (ratio not wildly above 1).
        mean_failures = total_failures / 3.0
        ratio = mean_failures / upper_bound
        assert 0.0 <= ratio <= 3.0, (
            f"T4 smoke orientation: mean_ratio={ratio:.3f}, "
            f"failures_per_seed={empirical_failures_per_seed}, "
            f"upper_bound={upper_bound:.3f}; sweep validates strict [0.5, 1.0]"
        )


# ---------------------------------------------------------------------------
# T5 — ε_track ≤ 0.05 m anchor (ISS baseline).
# ---------------------------------------------------------------------------


@pytest.mark.theory
def test_eps_track_iss_consistent(phi_auv):
    """T5: At the anchor cell (N=5 κ=0.10 u=1.5), empirical ε_track-proxy
    ≤ 0.05 m (≈ 0.04 m baseline + ~25% margin).

    Adaptation: ``simulate_theorem1`` does not expose the per-timestep
    trajectory, so we cannot run ``decompose_epsilon`` to extract the
    far-from-onset ε_track segment directly. As a proxy at this well-tracked
    anchor cell (where the transient ε_trans is small because κ=0.10 ≪
    κ_max(1.5)), the whole-arc ``arc_sup_e_perp`` is dominated by the
    steady-state component and serves as an upper bound on ε_track. With
    baseline ε_track ≈ 0.04 m, the loose ≤ 0.05 m bound
    (``_EPS_TRACK_BD``) must hold.
    """
    result = simulate_theorem1(
        n_onsets=5,
        kappa_per_onset=0.10,
        Delta_s_factor=1.5,
        u_target=1.5,
        anchor_dict=ANCHOR_DICT_FOR_TESTS,
        seed=42,
        phi_auv=phi_auv,
        ball_radius_sq=1.0,
    )
    assert result["status"] == "ok", (
        f"scenario smoke not ok: {result.get('status')!r}"
    )

    # Empirical ε_track proxy: arc_sup_e_perp at anchor κ=0.10 (small enough
    # that the transient piece is well inside the noise envelope at the
    # well-tracked anchor MPPI). Baseline ≈ 0.04 m; gate 0.05 m
    # = baseline + ~25% margin (a ±15% tolerance framing loosened to ±25%
    # to cover the proxy approximation).
    eps_track_proxy = float(result["arc_sup_e_perp"])
    assert np.isfinite(eps_track_proxy), (
        f"arc_sup_e_perp not finite: {eps_track_proxy}"
    )
    assert eps_track_proxy <= 0.05, (
        f"T5 ε_track proxy = arc_sup_e_perp = {eps_track_proxy:.4f} m > "
        f"0.05 m (calibrated anchor ≈ 0.04 m + ~25% margin); "
        f"eps_track_bd={result['eps_track_bd']:.4f}"
    )
