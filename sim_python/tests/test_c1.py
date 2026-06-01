"""C1 geometric-necessity tests (T0–T6).

The tests anchor on the C1 results of the accompanying paper (Sec. 3.1/4.1):
- Controller-free necessity at `κ > 1/R_min(u)`.
- Vertical pitch cap at 30°.
- Additive (V̄_c / (u_lo·R_min)) joint-C1 current correction.
- Speed-aware r-cap saturates BEFORE Nomoto.

The achieved-κ contract is the load-bearing one: achieved κ (post-saturation)
is the discriminator — controller commands never reach past the plant wall.

Slow tests are marked ``@pytest.mark.slow``; theory-bound tests are marked
``@pytest.mark.theory`` (markers registered in conftest.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from sim_python.scenarios.c1_probe import simulate_c1_probe
from sim_python.scenarios.c1_vertical_probe import simulate_c1_vertical_probe


# ---------------------------------------------------------------------------
# Anchor dict (loaded once at module-import from nominal_anchor.yaml).
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ANCHOR_YAML = _REPO_ROOT / "sim_python" / "configs" / "nominal_anchor.yaml"
with _ANCHOR_YAML.open("r") as fh:
    _NOMINAL_ANCHOR = yaml.safe_load(fh)

# make_mppi_controller accepts both flat (nominal_anchor.yaml) and nested
# shapes. We pass the flat shape here so the λ-lock guard reads the
# top-level λ directly.
ANCHOR_DICT_FOR_TESTS = {
    "lambda": float(_NOMINAL_ANCHOR["lambda"]),
    "Sigma_diag": list(_NOMINAL_ANCHOR["Sigma_diag"]),
    "K": int(_NOMINAL_ANCHOR["K"]),
    "H": int(_NOMINAL_ANCHOR["H"]),
    "rollout_dt": float(_NOMINAL_ANCHOR["rollout_dt"]),
    "cost_w": dict(_NOMINAL_ANCHOR["cost_w"]),
    # Sigma_scale=1.0 is the identity for the nested shape (not used here
    # since Sigma_diag is explicit, but included so the MPPI factory's
    # auto-detect picks the flat path unambiguously).
    "Sigma_scale": 1.0,
}


# ---------------------------------------------------------------------------
# T0 — module-import smoke (conftest fixtures unused; cheapest possible).
# ---------------------------------------------------------------------------


def test_c1_modules_import_clean():
    """C1 modules import cleanly (smoke, no theory cite)."""
    from sim_python.scenarios import (  # noqa: F401
        c1_probe,
        c1_vertical_probe,
        controller_zoo,
    )


# ---------------------------------------------------------------------------
# T1 — R_min anchor consistency.
# ---------------------------------------------------------------------------


@pytest.mark.theory
def test_R_min_T2_consistency(phi_auv):
    """R_min(u=1.5) ≈ 7.20 m within 5%; finite elsewhere.

    Independently verified R_min anchor max Δ=0.44%; we use a loose 5% so
    plant-table interp bias is absorbed.
    """
    R = phi_auv.R_min(1.5)
    assert 7.20 * 0.95 <= R <= 7.20 * 1.05, (
        f"R_min(1.5)={R:.4f} not within 5% of T2 anchor 7.20 m"
    )
    # Spot-check 2 more u in-range values — must be finite & positive
    # (monotone curve).
    R_lo = phi_auv.R_min(1.0)
    assert np.isfinite(R_lo) and R_lo > 0.0, (
        f"R_min(1.0)={R_lo!r} not finite-positive"
    )
    R_hi = phi_auv.R_min(2.0)
    assert np.isfinite(R_hi) and R_hi > 0.0, (
        f"R_min(2.0)={R_hi!r} not finite-positive"
    )


# ---------------------------------------------------------------------------
# T2 — Controller-free necessity (the headline C1 assertion).
# ---------------------------------------------------------------------------


@pytest.mark.theory
@pytest.mark.slow
def test_C1_controller_free_necessity(phi_auv):
    """At κ > 1/R_min(u), ALL controllers fail (controller-free).

    Cite: accompanying paper Sec. 3.1/4.1.

    Reduced from the full 30-seed Monte Carlo to 3 seeds for pytest speed;
    the corresponding tolerance is relaxed from ≥0.95 to ≥0.66. The full
    ≥0.95 demonstration lives in the full Monte Carlo sweep (4320 rows).
    """
    u = 1.5
    kappa_violate = 1.2 / phi_auv.R_min(u)  # 20% over the wall
    fail_rates = {}
    for ctrl in ["P", "LOS", "openloop", "mppi"]:
        fail_count = 0
        for seed in (42, 43, 44):
            r = simulate_c1_probe(
                kappa_h_max=kappa_violate,
                u_target=u,
                V_bar_c=0.0,
                controller_name=ctrl,
                seed=seed,
                phi_auv=phi_auv,
                t_end=15.0,
                dt=0.01,
                anchor_dict=ANCHOR_DICT_FOR_TESTS if ctrl == "mppi" else None,
            )
            # Failure proxy (achieved-κ contract): the achieved-κ
            # wall floor combined with the e_⊥ collision/lost flags.
            achieved_ratio = r["max_achieved_kappa"] / kappa_violate
            failed = (
                r["lost_flag"]
                or r["collision_flag"]
                or (achieved_ratio < 0.85)
            )
            if failed:
                fail_count += 1
        fail_rates[ctrl] = fail_count / 3.0
        assert fail_rates[ctrl] >= 0.66, (
            f"controller {ctrl!r} fail-rate {fail_rates[ctrl]:.2f} < 0.66 "
            f"at κ=1.2/R_min(1.5)={kappa_violate:.4f} 1/m "
            "(D12 controller-free necessity expects 4-of-4 failure)"
        )
    # Diagnostic print (pytest -s) — does not affect pass/fail.
    print(f"\n[T2] fail-rates per controller: {fail_rates}")


# ---------------------------------------------------------------------------
# T3 — Sufficiency at 50% margin (dual to T2).
# ---------------------------------------------------------------------------


@pytest.mark.theory
@pytest.mark.slow
def test_C1_kappa_below_bound_passes(phi_auv):
    """Sufficiency: κ = 0.5/R_min(u) → all 4 controllers track.

    Cite: accompanying paper Sec. 3.1/4.1 (necessity vs sufficiency dual).

    Reduced from 30 seeds × 4 controllers to 1 seed × 4 controllers; the
    relaxed acceptance is per-controller (no per-controller Monte Carlo).
    Uses `mean_achieved_kappa` (post-warm-up median) ∈ [0.80, 1.20] —
    **steady-state** tracking measure.

    The metric is the steady-state achieved κ rather than
    `max_achieved_kappa`: max-over-trajectory captures the transient
    r-overshoot at the lead-in→arc κ step discontinuity (path tangent
    rotates 90° as vehicle enters circle), which is normal feedback-control
    transient behavior, NOT a sufficiency violation. C1 sufficiency is about
    **steady-state** achievability of commanded κ, not transient peaks.
    `mean_achieved_kappa` (post-warm-up median, computed at
    `c1_probe.py:_compute_achieved_kappa_stats`) measures steady state.
    """
    u = 1.5
    kappa_safe = 0.5 / phi_auv.R_min(u)
    for ctrl in ["P", "LOS", "openloop", "mppi"]:
        r = simulate_c1_probe(
            kappa_h_max=kappa_safe,
            u_target=u,
            V_bar_c=0.0,
            controller_name=ctrl,
            seed=42,
            phi_auv=phi_auv,
            t_end=15.0,
            dt=0.01,
            anchor_dict=ANCHOR_DICT_FOR_TESTS if ctrl == "mppi" else None,
        )
        assert not r["lost_flag"], (
            f"{ctrl!r} lost at safe κ={kappa_safe:.4f} 1/m "
            f"(sup_e_perp={r['sup_e_perp']:.3f})"
        )
        assert not r["collision_flag"], (
            f"{ctrl!r} collided at safe κ={kappa_safe:.4f} 1/m "
            f"(sup_e_perp={r['sup_e_perp']:.3f})"
        )
        # Use mean_achieved_kappa (post-warm-up median) for steady-state
        # measurement — C1 sufficiency is steady-state, not transient.
        ratio = r["mean_achieved_kappa"] / kappa_safe
        assert 0.80 <= ratio <= 1.20, (
            f"{ctrl!r}: STEADY-STATE achieved/commanded κ ratio {ratio:.3f} "
            "outside [0.80, 1.20] at safe regime "
            "(D12 sufficiency is steady-state; transient overshoot allowed)"
        )


# ---------------------------------------------------------------------------
# T4 — Vertical γ-cap.
# ---------------------------------------------------------------------------


@pytest.mark.theory
def test_vertical_gamma_cap(phi_auv):
    """Hard pitch cap at 30° → achieved γ caps at γ_max(rpm).

    Cite: accompanying paper Sec. 3.1/4.1 (vertical channel).

    - Safe: γ_path = 10° (well under γ_max ≈ 22.5°@RPM700) → tracking OK.
    - Failure: γ_path = 35° → pitch saturates at 30°; achieved γ ≤ γ_max.
    """
    # ----- Safe regime --------------------------------------------------
    r_safe = simulate_c1_vertical_probe(10.0, 700, 42, phi_auv, t_end=15.0)
    assert not r_safe["vertical_failure_flag"], (
        f"safe γ_path=10° flagged failure: r_safe={r_safe}"
    )
    assert abs(r_safe["max_achieved_gamma_deg"] - 10.0) < 1.5, (
        f"safe achieved γ={r_safe['max_achieved_gamma_deg']:.2f}° "
        "not within 1.5° of commanded 10°"
    )

    # ----- Failure regime ----------------------------------------------
    r_fail = simulate_c1_vertical_probe(35.0, 700, 42, phi_auv, t_end=15.0)
    assert r_fail["pitch_saturation_flag"], (
        "γ_path=35° should saturate θ at 30° (D14 hard cap)"
    )
    assert r_fail["vertical_failure_flag"], (
        "γ_path=35° should flag vertical_failure (achieved ≠ commanded)"
    )
    gamma_cap_deg = float(np.degrees(phi_auv.gamma_max(700)))
    # 1.0° head-room absorbs Nomoto overshoot before pitch clip.
    assert r_fail["max_achieved_gamma_deg"] < gamma_cap_deg + 1.0, (
        f"achieved γ={r_fail['max_achieved_gamma_deg']:.2f}° "
        f"exceeds γ_max(700)={gamma_cap_deg:.2f}° (D14 violated)"
    )


# ---------------------------------------------------------------------------
# T5 — Joint C1 with current (additive correction).
# ---------------------------------------------------------------------------


@pytest.mark.theory
@pytest.mark.slow
def test_C1_V_c_additive_conservative(phi_auv):
    """Joint C1: V̄_c shrinks the trackable-κ window monotonically.

    Cite: accompanying paper Sec. 3.1/4.1 (joint C1 with current).

    Compare sup|e_⊥| at κ near the edge (85% of 1/R_min) for V̄_c ∈
    {0, 0.15}; the V̄_c=0.15 case must NOT improve over baseline (lower
    bound: 0.95 × baseline accommodates a small numerical jitter).
    """
    u = 1.5
    kappa_edge = 0.85 / phi_auv.R_min(u)  # marginal w/o current
    # Baseline: no current.
    r0 = simulate_c1_probe(
        kappa_h_max=kappa_edge,
        u_target=u,
        V_bar_c=0.0,
        controller_name="mppi",
        seed=42,
        phi_auv=phi_auv,
        t_end=15.0,
        dt=0.01,
        anchor_dict=ANCHOR_DICT_FOR_TESTS,
    )
    # With head-on current at 0.15 m/s.
    r1 = simulate_c1_probe(
        kappa_h_max=kappa_edge,
        u_target=u,
        V_bar_c=0.15,
        controller_name="mppi",
        seed=42,
        phi_auv=phi_auv,
        t_end=15.0,
        dt=0.01,
        anchor_dict=ANCHOR_DICT_FOR_TESTS,
    )
    assert r1["sup_e_perp"] >= r0["sup_e_perp"] * 0.95, (
        f"V̄_c=0.15 sup_e_perp={r1['sup_e_perp']:.3f} not non-improving "
        f"vs baseline {r0['sup_e_perp']:.3f} (joint-C1 D8 monotone)"
    )


# ---------------------------------------------------------------------------
# T6 — Achieved-κ contract: achieved κ saturates at κ_max(u).
# ---------------------------------------------------------------------------


@pytest.mark.theory
def test_achieved_kappa_saturates_above_kappa_max(phi_auv):
    """Achieved-κ contract: speed-aware r-cap saturates achieved κ at 1/R_min(u).

    Cite: accompanying paper Sec. 3.1/4.1.

    Excludes MPPI from this assertion: MPPI's cost penalises r and won't
    push the plant all the way to the wall (cost-aware controllers won't
    saturate; they back off). The wall is verified on the 3 "push to the
    wall" controllers (P, LOS, openloop), which DO command past κ_max.

    Tolerance ±2% absorbs the 1-dt discrete-time overshoot (r may overshoot
    r_cap by 1-2% in one dt before clip).
    """
    u = 1.5
    kappa_max_u = 1.0 / phi_auv.R_min(u)
    kappa_unsafe = 2.0 * kappa_max_u  # 200% of wall
    for ctrl in ["P", "LOS", "openloop"]:
        r = simulate_c1_probe(
            kappa_h_max=kappa_unsafe,
            u_target=u,
            V_bar_c=0.0,
            controller_name=ctrl,
            seed=42,
            phi_auv=phi_auv,
            t_end=10.0,
            dt=0.01,
        )
        ratio = r["max_achieved_kappa"] / kappa_max_u
        assert 0.98 <= ratio <= 1.02, (
            f"{ctrl!r}: achieved/κ_max(u) ratio = {ratio:.4f} not within "
            f"[0.98, 1.02] (T-2 wall expected at exactly κ_max(u))"
        )
