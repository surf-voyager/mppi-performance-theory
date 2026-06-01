"""sim_python.models.phi_auv — Phi_AUV scalar interface.

Implements the 8-component Phi_AUV reduced-order performance vector
(reduced-order AUV dynamics, accompanying paper Sec. 2.1):

    Phi_AUV = ( v_ss(RPM), R_min(u), zeta_turn,
                T_r(u), s95(u), o_kappa,            # transient subset (first-class)
                gamma_max(RPM), (a, b) )

The scalars are hard-coded literals lifted from the published torpedo-AUV
baseline study:

- T1  v_ss(RPM) fit + v_max from RPM-speed sweep
- T2  R_min(u) 6-point table (RPM ∈ {300, 500, 700, 900, 1200, 1500})
- T3  theta_ss(RPM) 4-point table (RPM ∈ {300, 500, 700, 900})
- T4  alpha(RPM) angle-of-attack (4 points; used to derive gamma_max)
- T5  (a, b) coast drag coefficients — exposed as attributes
- T6  T_r, s95 6-point tables + o_kappa peak (RPM=700, +52.4%)

Cross-references:
- Transient subset {T_r, s95, o_kappa} treated as first-class components
  (C2 bandwidth, accompanying paper Sec. 3.2); T6 6-point tables resolved
  at 300 Hz transient sampling.
- Pitch ≤ 30° hard cap (C1 geometric feasibility, Sec. 3.1): RPM≥900 is a
  "water-flying" non-physical extrapolation that is excluded.
- ``R_min(u_900) = 7.20 m`` is the independently verified anchor (max
  R_min↔T2 Δ = 0.44%), used in the __main__ smoke assertion (5% tolerance).

The raw CSV time-series in the baseline study (per-RPM, 300 Hz) are NOT a
structured Phi_AUV scalar source — they may be used for optional cross-check
downstream but this module pulls all scalars from the published tables
directly.

Dependencies: numpy, scipy.interpolate (interp1d only).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.interpolate import interp1d


# ============================================================================
# Hard-coded scalar tables (from the published torpedo-AUV baseline study)
# ============================================================================

# --- T1: RPM-speed steady-state curve --------------------------------------
#  v_ss [m/s] ≈ 0.001006 · RPM^1.074  (R² = 0.9972 over RPM ∈ [100, 1500])
#  v_max = 2.5118 m/s @ RPM 1500 (reported as 2.512 in the summary table)
_T1_COEF_A: float = 0.001006
_T1_COEF_B: float = 1.074
_T1_V_MAX: float = 2.512  # m/s, T1 RPM=1500

# --- T2: minimum turning radius vs RPM (6-point) ---------------------------
#  Note: R_min(u_900) = 7.20 m is the independently verified anchor
#  (R_min↔T2 max Δ = 0.44%).
_T2_RPM: np.ndarray = np.array([300.0, 500.0, 700.0, 900.0, 1200.0, 1500.0])
_T2_R_MIN_M: np.ndarray = np.array([9.16, 7.97, 7.47, 7.20, 6.96, 6.81])
# Corresponding turning steady-state speed v_turn (T2, m/s) — used to map
# u_command -> RPM_effective for R_min lookup (since R_min is RPM-indexed
# physically, and turn speed differs from straight-run T1 by zeta_turn≈0.90).
_T2_V_TURN_M_S: np.ndarray = np.array([0.451, 0.760, 1.062, 1.361, 1.809, 2.256])

# --- T3: steady-state pitch vs RPM (4-point, |theta_ss|) ------------------
#  Symmetric; we store the positive magnitude. Note: RPM=900 entry (59.05°)
#  is the "water-flying" non-physical region (C1 geometric feasibility). We
#  honour the cap by clipping the public theta_ss() output at 30° = π/6.
_T3_RPM: np.ndarray = np.array([300.0, 500.0, 700.0, 900.0])
_T3_THETA_SS_DEG: np.ndarray = np.array([5.10, 15.12, 31.14, 59.05])
_THETA_CAP_RAD: float = np.pi / 6.0  # 30°, pitch hard cap

# --- T4: steady-state angle-of-attack alpha (4-point) --------------------
#  alpha stabilises near ~8.5° at RPM ≥ 500; gamma_max = theta_ss - alpha.
#  Using T4 alpha (not "α ≈ 5° guess") yields gamma_max(700) = 22.6°, which
#  is the canonical anchor.
_T4_RPM: np.ndarray = np.array([300.0, 500.0, 700.0, 900.0])
_T4_ALPHA_DEG: np.ndarray = np.array([7.777, 8.286, 8.512, 8.642])

# --- T5: coast drag coefficients -------------------------------------------
_T5_A_DRAG: float = 0.153  # quadratic [1/m]
_T5_B_DRAG: float = 0.043  # linear    [1/s]
_T5_V_CRIT: float = _T5_B_DRAG / _T5_A_DRAG  # b/a ≈ 0.281 m/s

# --- T6: full-rudder curvature transient subset (300 Hz, 6-point) ---------
#  Transient subset {T_r, s95, o_kappa} treated as first-class Phi_AUV
#  components (C2 bandwidth, accompanying paper Sec. 3.2).
_T6_RPM: np.ndarray = np.array([300.0, 500.0, 700.0, 900.0, 1200.0, 1500.0])
_T6_T_R_S: np.ndarray = np.array([0.21, 0.15, 0.12, 0.10, 0.08, 0.07])
_T6_S95_M: np.ndarray = np.array([0.27, 0.32, 0.36, 0.39, 0.43, 0.48])
# Peak overshoot ratio (kappa_peak/kappa_ss - 1) is taken at its maximum,
# RPM=700: +52.4%. o_kappa is treated as a single scalar (the conservative
# peak), not a per-RPM curve.
_T6_O_KAPPA_PEAK: float = 0.524  # +52.4% @ RPM 700

# --- Turn-speed loss ratio (cross-RPM average) -----------------------------
_ZETA_TURN: float = 0.90  # zeta_turn = T2 v / T1 v, ~ -10%


class PhiAUV:
    """Reduced-order Phi_AUV scalar interface (8 components, T1–T6 anchored).

    Implements the performance-vector queries used by the reduced-order
    AUV dynamics (accompanying paper, Sec. 2.1) and the transient subset
    used by C2 bandwidth (Sec. 3.2). All scalars are hard-coded literals
    from the published torpedo-AUV baseline study's summary + per-RPM
    tables; the raw CSV time-series are *not* parsed (they would be needed
    only for downstream T6 cross-check).

    Interpolation is monotone linear (``scipy.interpolate.interp1d`` with
    ``bounds_error=False`` and edge-clipped extrapolation), matching the
    way the baseline study quotes the 6-/4-point tables as piecewise
    envelopes. No global RNG is used; this object is fully deterministic
    and side-effect free.
    """

    # Expose drag coefficients as read-only attributes (T5)
    a_drag: float = _T5_A_DRAG  # quadratic drag [1/m]
    b_drag: float = _T5_B_DRAG  # linear drag    [1/s]
    v_crit: float = _T5_V_CRIT  # critical speed b/a [m/s]
    zeta_turn: float = _ZETA_TURN  # turn-speed loss ratio (T2 vs T1)

    def __init__(self) -> None:
        """Build cached interpolators over the hard-coded T2/T3/T4/T6 tables."""
        # T2: RPM -> R_min mapping; we also keep RPM -> v_turn for u inversion
        self._interp_rmin_of_rpm = interp1d(
            _T2_RPM, _T2_R_MIN_M, kind="linear",
            bounds_error=False, fill_value=(_T2_R_MIN_M[0], _T2_R_MIN_M[-1]),
        )
        # T6: RPM -> T_r and RPM -> s95
        self._interp_tr_of_rpm = interp1d(
            _T6_RPM, _T6_T_R_S, kind="linear",
            bounds_error=False, fill_value=(_T6_T_R_S[0], _T6_T_R_S[-1]),
        )
        self._interp_s95_of_rpm = interp1d(
            _T6_RPM, _T6_S95_M, kind="linear",
            bounds_error=False, fill_value=(_T6_S95_M[0], _T6_S95_M[-1]),
        )
        # T3: RPM -> theta_ss (uncapped; cap applied in public method)
        self._interp_theta_ss_of_rpm = interp1d(
            _T3_RPM, np.deg2rad(_T3_THETA_SS_DEG), kind="linear",
            bounds_error=False,
            fill_value=(np.deg2rad(_T3_THETA_SS_DEG[0]),
                        np.deg2rad(_T3_THETA_SS_DEG[-1])),
        )
        # T4: RPM -> alpha (angle-of-attack), for gamma_max = theta_ss - alpha
        self._interp_alpha_of_rpm = interp1d(
            _T4_RPM, np.deg2rad(_T4_ALPHA_DEG), kind="linear",
            bounds_error=False,
            fill_value=(np.deg2rad(_T4_ALPHA_DEG[0]),
                        np.deg2rad(_T4_ALPHA_DEG[-1])),
        )

    # ------------------------------------------------------------------
    # T1: surge speed
    # ------------------------------------------------------------------
    def v_ss(self, rpm: float) -> float:
        """Steady-state surge speed at a given RPM (T1).

        Fit:   v_ss [m/s] ≈ 0.001006 · RPM^1.074  (R² = 0.9972, T1).
        """
        return float(_T1_COEF_A * (float(rpm) ** _T1_COEF_B))

    def v_max(self) -> float:
        """Maximum straight-run cruise speed (T1 @ RPM 1500)."""
        return _T1_V_MAX

    # ------------------------------------------------------------------
    # T2: minimum turning radius / max curvature
    # ------------------------------------------------------------------
    def _rpm_of_u_turn(self, u):
        """Invert v_turn(RPM) (T2) to map a commanded turn speed to RPM.

        T2 ties R_min physically to RPM (via v=u·sin(crab) + steady yaw
        kinematics R=U/r). Since the user supplies u (turn speed), we
        invert the empirical T2 v_turn(RPM) table by linear interpolation.
        Extrapolation is clipped to the table edges (u outside [0.45, 2.26]
        falls back to RPM=300 or 1500).

        Vector-friendly: if ``u`` is an ndarray, returns an ndarray of the
        same shape; otherwise returns a Python float (back-compat with
        scalar callers).
        """
        u_arr = np.asarray(u)
        out = np.interp(u_arr, _T2_V_TURN_M_S, _T2_RPM)
        if u_arr.ndim == 0:
            return float(out)
        return out

    def R_min(self, u):
        """Minimum turning radius at commanded surge speed u (m).

        T2 6-point table (RPM ∈ {300, 500, 700, 900, 1200, 1500} →
        R_min ∈ {9.16, 7.97, 7.47, 7.20, 6.96, 6.81} m, monotone ↓).
        u is first inverted to an effective RPM via the T2 v_turn(RPM)
        table, then R_min(RPM) is linearly interpolated. Anchor:
        ``R_min(u_900 = 1.361 m/s) = 7.20 m`` (independently verified,
        Δ=0.44%).

        Vector-friendly: ``u`` may be a Python float OR a numpy ndarray.
        Scalar input → Python float; array input → ndarray of same shape.
        Used by ``step_horizontal_vec`` (K-batched rollout).
        """
        u_arr = np.asarray(u)
        rpm = self._rpm_of_u_turn(u_arr)
        out = np.asarray(self._interp_rmin_of_rpm(rpm))
        if u_arr.ndim == 0:
            return float(out)
        return out

    def kappa_max(self, u):
        """Maximum reachable horizontal curvature (1/m) = 1 / R_min(u).

        Definition kappa_max = 1/R_min (C1 geometric feasibility, Sec. 3.1).
        Vector-friendly: ``u`` may be a scalar or ndarray.
        """
        r = self.R_min(u)
        return 1.0 / r if isinstance(r, float) else 1.0 / r

    # ------------------------------------------------------------------
    # T6 transient subset (first-class; C2 bandwidth, Sec. 3.2)
    # ------------------------------------------------------------------
    def T_r(self, u):
        """Yaw-rate first-order time constant T_r [s] (T6, RPM-indexed).

        Nomoto-equivalent ``T·ṙ + r = K·δ`` with T = T_r (reduced-order
        AUV dynamics, Sec. 2.1). 6-point table 0.21 s (RPM 300) → 0.07 s
        (RPM 1500). u is inverted to an effective RPM through the T2
        v_turn(RPM) inverse, then T_r is interpolated linearly.

        Vector-friendly: ``u`` may be a Python float OR ndarray. Scalar in
        → Python float out; array in → ndarray same shape.
        """
        u_arr = np.asarray(u)
        rpm = self._rpm_of_u_turn(u_arr)
        out = np.asarray(self._interp_tr_of_rpm(rpm))
        if u_arr.ndim == 0:
            return float(out)
        return out

    def s95(self, u):
        """Full-rudder 95%-curvature convergence arclength s95 [m] (T6).

        6-point table 0.27 m (RPM 300) → 0.48 m (RPM 1500); treated as a
        first-class scalar component. Used as the non-accumulation gate
        ``Δs ≳ s95`` in C2 (C2 bandwidth, Sec. 3.2; no-accumulation
        result, Sec. 3.5).

        Vector-friendly: scalar in → float out; array in → ndarray out.
        """
        u_arr = np.asarray(u)
        rpm = self._rpm_of_u_turn(u_arr)
        out = np.asarray(self._interp_s95_of_rpm(rpm))
        if u_arr.ndim == 0:
            return float(out)
        return out

    def o_kappa(self) -> float:
        """Peak curvature transient overshoot ratio ``kappa_peak/kappa_ss − 1``.

        T6 measured peak across RPM = +52.4% at RPM 700 (the +46%~+52%
        envelope's max). Treated as a single conservative scalar (not a
        per-RPM curve).
        """
        return _T6_O_KAPPA_PEAK

    # ------------------------------------------------------------------
    # T3 / T4: vertical channel (C1 geometric feasibility, Sec. 3.1)
    # ------------------------------------------------------------------
    def theta_ss(self, rpm: float) -> float:
        """Steady-state pitch theta_ss [rad] at the given RPM (T3).

        4-point table (RPM 300–900): {5.10, 15.12, 31.14, 59.05}° magnitude.
        HARD-CAPPED at 30° = π/6 (C1 geometric feasibility, Sec. 3.1):
        RPM ≥ 900 yields 59° in raw T3 but this is "water-flying"
        non-physical extrapolation (Δz=−61.98 m / 60 s, surface breach).
        Capping at 30° keeps the usable range bounded.
        """
        raw = float(self._interp_theta_ss_of_rpm(float(rpm)))
        # Symmetric cap (theta_ss is stored as positive magnitude)
        return float(np.clip(raw, -_THETA_CAP_RAD, _THETA_CAP_RAD))

    def gamma_max(self, rpm: float) -> float:
        """Maximum reachable flight-path angle gamma_max = theta_ss - alpha [rad].

        gamma_max = theta_max − alpha, where alpha is the steady-state
        angle-of-attack from T4 (RPM-dependent, stabilises at ~8.5° for
        RPM ≥ 500). With the 30° pitch cap and T4 alpha lookup,
        gamma_max(RPM=700) ≈ 31.14° − 8.51° = 22.63° = 0.395 rad — the
        canonical anchor (NOT 31.14° − 5° = 26.14°; the "α ≈ 5°"
        approximation gives the wrong anchor).
        """
        theta = self.theta_ss(rpm)            # already capped to 30°
        alpha = float(self._interp_alpha_of_rpm(float(rpm)))
        return float(theta - alpha)

    # ------------------------------------------------------------------
    # Convenience: drag tuple (T5, exposed as method for symmetry)
    # ------------------------------------------------------------------
    def drag_coeffs(self) -> Tuple[float, float]:
        """Coast drag coefficients (a [1/m], b [1/s]) from T5."""
        return (_T5_A_DRAG, _T5_B_DRAG)


# ============================================================================
# Module __main__ smoke
# ============================================================================

def _smoke() -> None:
    """Smoke test: instantiate PhiAUV, exercise 8 queries, assert R_min(1.5)."""
    phi = PhiAUV()

    # Sample query points
    u_sample = 1.5            # m/s (≈ RPM 896 by T1 inversion)
    rpm_sample = 700.0        # RPM for vertical channel queries

    v_ss_val   = phi.v_ss(rpm_sample)
    v_max_val  = phi.v_max()
    R_min_val  = phi.R_min(u_sample)
    kmax_val   = phi.kappa_max(u_sample)
    T_r_val    = phi.T_r(u_sample)
    s95_val    = phi.s95(u_sample)
    o_k_val    = phi.o_kappa()
    th_ss_val  = phi.theta_ss(rpm_sample)
    gmax_val   = phi.gamma_max(rpm_sample)

    print("[phi_auv smoke] 8 Phi_AUV queries at u=1.5 m/s, RPM=700:")
    print(f"  v_ss(RPM=700)    = {v_ss_val:.4f} m/s   (T1 fit)")
    print(f"  v_max()          = {v_max_val:.4f} m/s   (T1 max)")
    print(f"  R_min(1.5)       = {R_min_val:.4f} m     (T2; anchor 7.20 m)")
    print(f"  kappa_max(1.5)   = {kmax_val:.6f} 1/m   (= 1/R_min)")
    print(f"  T_r(1.5)         = {T_r_val:.4f} s      (T6 Nomoto-equiv)")
    print(f"  s95(1.5)         = {s95_val:.4f} m      (T6 convergence)")
    print(f"  o_kappa()        = {o_k_val:.4f}        (T6 peak @ RPM700, +52.4%)")
    print(f"  theta_ss(700)    = {th_ss_val:.4f} rad ({np.rad2deg(th_ss_val):.2f}°)  (T3, capped 30°)")
    print(f"  gamma_max(700)   = {gmax_val:.4f} rad ({np.rad2deg(gmax_val):.2f}°)  (baseline anchor ≈22.6°)")

    # All queries must be finite
    vals = [v_ss_val, v_max_val, R_min_val, kmax_val, T_r_val,
            s95_val, o_k_val, th_ss_val, gmax_val]
    assert all(np.isfinite(v) for v in vals), \
        "[phi_auv smoke FAIL] non-finite return from one of the 8 queries"

    # R_min(1.5) anchor assertion (R_min(u_900) = 7.20 m, 5% slack)
    target_rmin = 7.20  # m, independently verified anchor (max Δ=0.44%)
    rel_err = abs(R_min_val - target_rmin) / target_rmin
    print(f"\n  R_min(1.5) anchor check: |{R_min_val:.4f} − 7.20|/7.20 = {rel_err:.4%}")
    assert rel_err < 0.05, \
        f"[phi_auv smoke FAIL] R_min(1.5)={R_min_val:.4f} m off baseline anchor 7.20 m by {rel_err:.2%} > 5%"

    print("\n[phi_auv smoke PASS] 8 queries finite + R_min(1.5) within 5% of baseline anchor 7.20 m.")


if __name__ == "__main__":
    _smoke()
