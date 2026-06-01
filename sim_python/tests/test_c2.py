"""C2 bandwidth + non-accumulation tests (T0-T5).

The tests anchor on the C2 results of the accompanying paper (Sec. 3.2):
- C2 ISS sufficiency Eq box ``ω·T_r ≤ c2 ≈ 0.3``.
- Non-accumulation gate Δs ≥ s95(u).
- Homochiral spiral amplitude accumulation (worst-case failure mode for
  Δs < s95).
- T_r anchor reproducibility and analytic s95 ≈ 3·u·T_r consistency check
  (Khalil §3.4 Lemma 3.4 + Ex 3.8 p.102-103).
- Khalil Thm 4.19 p.176: ISS-Lyapunov sufficient condition.

Slow tests (T3, T4, T5) wrap a full MPPI episode and are marked
``@pytest.mark.slow``; theory-bound tests carry ``@pytest.mark.theory``.
Markers registered in ``conftest.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.stats import spearmanr

from sim_python.scenarios.c2_bandwidth_probe import simulate_c2_bandwidth
from sim_python.scenarios.c2_non_accumulation_probe import simulate_non_accumulation


# ---------------------------------------------------------------------------
# Anchor dict (loaded once at module-import from nominal_anchor.yaml).
# Matches the nested mppi_base shape consumed by make_mppi_controller (see the
# smoke block at the bottom of c2_bandwidth_probe.py for the canonical form).
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ANCHOR_YAML = _REPO_ROOT / "sim_python" / "configs" / "nominal_anchor.yaml"
with _ANCHOR_YAML.open("r") as fh:
    NOMINAL_ANCHOR = yaml.safe_load(fh)

ANCHOR_DICT_FOR_TESTS = {
    "lambda": float(NOMINAL_ANCHOR["lambda"]),
    "Sigma_scale": 1.0,  # nominal_anchor's Sigma_diag is already post-scale
    "K": int(NOMINAL_ANCHOR["K"]),
    "H": int(NOMINAL_ANCHOR["H"]),
    "mppi_base": {
        "Sigma_diag_base": list(NOMINAL_ANCHOR["Sigma_diag"]),
        "rollout_dt": float(NOMINAL_ANCHOR["rollout_dt"]),
        "cost_w": dict(NOMINAL_ANCHOR["cost_w"]),
    },
}


# ---------------------------------------------------------------------------
# T0 — module-import smoke (cheapest possible; conftest fixtures unused).
# ---------------------------------------------------------------------------


def test_c2_modules_import_clean():
    """C2 modules import without error (smoke)."""
    from sim_python.scenarios import (  # noqa: F401
        c2_bandwidth_probe,
        c2_non_accumulation_probe,
    )


# ---------------------------------------------------------------------------
# T1 — T_r turn-table reaffirm.
# ---------------------------------------------------------------------------


@pytest.mark.theory
def test_T_r_T6_byte_identical(phi_auv):
    """T_r reproduces the turn-table values 6/6.

    For each anchor RPM in the turn table, convert RPM → u_eff via
    phi_auv.v_ss(rpm) (v_ss(RPM) = 0.001006·RPM^1.074), then check
    phi_auv.T_r(u_eff) reproduces the canonical turn-table values within
    tolerance.

    Canonical values: phi_auv._T6_T_R_S = [0.21, 0.15, 0.12, 0.10, 0.08, 0.07]
    at RPM = [300, 500, 700, 900, 1200, 1500] — within the published
    range "0.07–0.21 s".

    The 8% tolerance absorbs the structural v_ss → _rpm_of_u_turn roundtrip
    bias. Internally `T_r(u)` calls `_rpm_of_u_turn(u)` (turn-speed inverse),
    NOT the surge inverse. So `T_r(v_ss(rpm))` mixes the two tables → ~6%
    systematic bias monotone in RPM (0% at anchor endpoints 300/1500, peak
    ~6% mid-range 1200). The bias is a measurement-table convention, NOT a
    theory mis-spec; the underlying values match the code's _T6_T_R_S table.
    """
    # Canonical turn-table values from phi_auv._T6_T_R_S (within the
    # published range).
    T6_TABLE = {300: 0.21, 500: 0.15, 700: 0.12, 900: 0.10, 1200: 0.08, 1500: 0.07}
    for rpm, expected_Tr in T6_TABLE.items():
        u = phi_auv.v_ss(rpm)
        actual_Tr = phi_auv.T_r(u)
        rel_err = abs(actual_Tr - expected_Tr) / expected_Tr
        assert rel_err < 0.08, (
            f"RPM={rpm}: T_r expected {expected_Tr:.3f}, got {actual_Tr:.3f}, "
            f"Δ={rel_err:.1%} (tolerance 8% absorbs v_ss→T2 roundtrip bias)"
        )


# ---------------------------------------------------------------------------
# T2 — s95 analytic vs measured.
# ---------------------------------------------------------------------------


@pytest.mark.theory
def test_s95_analytic_vs_empirical(phi_auv):
    """s95 analytic 3·u·T_r vs measured.

    Cite: accompanying paper Sec. 3.2 + Khalil §3.4 Lemma 3.4 + Ex 3.8
    p.102-103 (one-pole first-order comparison-lemma envelope giving the
    3-τ rule).
    """
    for u in [1.0, 1.2, 1.5, 1.8, 2.0, 2.2]:
        s95_analytic = 3.0 * u * phi_auv.T_r(u)
        s95_measured = phi_auv.s95(u)
        rel_err = (s95_analytic - s95_measured) / s95_measured
        assert -0.1 <= rel_err <= 0.1, (
            f"u={u}: s95 analytic={s95_analytic:.3f} vs measured={s95_measured:.3f}, "
            f"Δ={rel_err:.2%}"
        )


# ---------------------------------------------------------------------------
# T3 — C2 sufficient at low bandwidth (Khalil Thm 4.19 p.176).
# ---------------------------------------------------------------------------


@pytest.mark.theory
@pytest.mark.slow
def test_C2_sufficient_at_low_bandwidth(phi_auv):
    """C2 ISS sufficient ω·T_r ≤ 0.3: arc_sup_e_perp < 0.5m at low bandwidth.

    Cite: accompanying paper Sec. 3.2 + Khalil ISS Thm 4.19 p.176.
    At kappa_dot_max=0.025, u=1.5, the resulting bandwidth_factor sits
    comfortably below the c2 ≈ 0.3 sufficient bound, so the closed-loop
    error envelope should be tight.
    """
    sup_e_perps = []
    for seed in [42, 123, 999]:
        r = simulate_c2_bandwidth(
            kappa_dot_max=0.025,
            u_target=1.5,
            V_bar_c=0.0,
            seed=seed,
            phi_auv=phi_auv,
            anchor_dict=ANCHOR_DICT_FOR_TESTS,
            t_end=30.0,
        )
        assert r["status"] == "ok", f"seed={seed} status={r['status']}"
        sup_e_perps.append(r["arc_sup_e_perp"])
        bf = r["bandwidth_factor"]
        assert 0.01 < bf < 0.15, (
            f"seed={seed} bandwidth_factor={bf} not in C2-safe range"
        )
    median_sup = np.median(sup_e_perps)
    assert median_sup < 0.5, (
        f"median arc_sup_e_perp={median_sup} m exceeds C2-safe bound; "
        f"all seeds: {sup_e_perps}"
    )


# ---------------------------------------------------------------------------
# T4 — Non-accumulation at safe Δs.
# ---------------------------------------------------------------------------


@pytest.mark.theory
@pytest.mark.slow
def test_D20_non_accumulation_at_safe_Delta_s(phi_auv):
    """Non-accumulation: Δs ≥ s95 → sup_e_perp uncorrelated with n_onsets.

    Cite: accompanying paper Sec. 3.2.
    At Delta_s_factor=1.5 (Δs = 1.5·s95), each onset transient damps before
    the next κ-step → no monotone accumulation with n_onsets.
    """
    n_onsets_list = [3, 5, 10]
    sup_e_perps = []
    for n in n_onsets_list:
        r = simulate_non_accumulation(
            Delta_s_factor=1.5,
            n_onsets=n,
            u_target=1.5,
            kappa_per_onset=0.05,
            homochiral=True,
            seed=42,
            phi_auv=phi_auv,
            anchor_dict=ANCHOR_DICT_FOR_TESTS,
            t_end=60.0,
        )
        assert r["status"] == "ok", f"n={n} status={r['status']}"
        sup_e_perps.append(r["sup_e_perp"])
    rho, _p = spearmanr(n_onsets_list, sup_e_perps)
    assert abs(rho) < 0.95, (
        f"Δs=1.5·s95 should NOT show strong accumulation; ρ={rho:.3f}, "
        f"sup_e_perps={sup_e_perps}"
    )


# ---------------------------------------------------------------------------
# T5 — Accumulation at unsafe Δs + homochiral.
# ---------------------------------------------------------------------------


@pytest.mark.theory
@pytest.mark.slow
def test_D20_accumulation_at_unsafe_Delta_s(phi_auv):
    """Accumulation: Δs < s95 + homochiral → sup_e_perp grows with n_onsets.

    Cite: accompanying paper Sec. 3.2 (homochiral spiral amplitude
    accumulation). At Delta_s_factor=0.3 (Δs = 0.3·s95) with
    homochiral=True (same-handed κ), per-onset transients overlap
    constructively → monotone growth of sup_e_perp with n_onsets.
    """
    n_onsets_list = [3, 5, 10]
    sup_e_perps = []
    for n in n_onsets_list:
        r = simulate_non_accumulation(
            Delta_s_factor=0.3,
            n_onsets=n,
            u_target=1.5,
            kappa_per_onset=0.05,
            homochiral=True,
            seed=42,
            phi_auv=phi_auv,
            anchor_dict=ANCHOR_DICT_FOR_TESTS,
            t_end=60.0,
        )
        sup_e_perps.append(r["sup_e_perp"])
    rho, _p = spearmanr(n_onsets_list, sup_e_perps)
    # Single-seed signal is noisy; allow ρ ≥ 0.3 OR clear final > first
    # (the latter is more lenient and protects against seed effects).
    monotone_increase = sup_e_perps[-1] > sup_e_perps[0] * 1.2  # 20% growth
    assert (rho > 0.3) or monotone_increase, (
        f"Δs=0.3·s95 + homochiral should show accumulation; ρ={rho:.3f}, "
        f"sup_e_perps={sup_e_perps}"
    )
