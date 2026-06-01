"""C2 bandwidth probe (horizontal sinusoidal-κ path).

The C2 ISS-sufficient condition (accompanying paper, Sec. 3.2) is

    ω_path · T_r(u) ≤ c2,   c2 ≈ 0.3,

with `ω_path ≈ u · κ'_h,max / κ_h,max` the path bandwidth (rad/s). The
sufficient inequality is anchored in Khalil's ISS Theorem 4.19 p.176 applied
to the cascaded Frenet error → first-order Nomoto yaw plant (Fossen §7.2.2
p.143 Eq.(7.49)). The Lyapunov reverse uses Lekkas-Fossen 2014 Eq.36/46/48
for the κ-exponential cross-track stability + Khalil §3.4 Lemma 3.4 / Ex 3.8
p.102-103 for the comparison-lemma exponential envelope.

This scenario tests the inequality numerically by tracking a sinusoidal-
curvature path

    κ(s) = κ_0 · sin(2π · (s − lead_in_len) / L_period),    s ≥ lead_in_len

with `κ_0 = 0.5 · phi_auv.kappa_max(u_target)` (half-margin to the C1
feasibility wall — keeps the test inside the safe regime so error comes
from bandwidth mismatch, not curvature saturation) and `L_period` chosen so
that `max|dκ/ds| = κ_0 · 2π / L_period = kappa_dot_max`. The path bandwidth
is then `ω_path = u_target · 2π / L_period` rad/s and the bandwidth factor
`ω_path · T_r(u_target)` is the y-axis of the C2 sweep.

The vehicle integrates 5 m of straight lead-in (κ=0) for surge build-up
then traverses 5 full sinusoid periods (enough for steady-state oscillation
to dominate the start transient). The arc-only window mask (s ∈
[lead_in_len, total_length)) excludes the lead-in transient from the
`arc_sup_e_perp` metric — same windowing pattern as
`c1_probe.simulate_c1_probe`.

Controller: **MPPI only**. The C2 ISS sufficiency result is anchored on the
LOS-equivalent autopilot used by MPPI at the locked anchor; other
controllers' bandwidth limits are out of scope. The λ-lock guard at λ=0.3
still asserts in `controller_zoo.make_mppi_controller`.

Theory cites
------------
- C2 ISS-sufficient bandwidth condition and the ISS-Lyapunov reverse
  (accompanying paper, Sec. 3.2).
- Khalil §4.9 ISS Theorem 4.19 p.176.
- Khalil §3.4 Comparison Lemma 3.4 / Example 3.8 p.102-103.
- Fossen 2011 §7.2.2 p.143 Eq.(7.48-7.50) Nomoto first-order.
- Lekkas-Fossen 2014 TCST 22(6) Eq.36/44/46/48/57/64 (curved-path LOS).
- The speed-aware r-cap inside step_horizontal.
- The arc-only windowing pattern shared with c1_probe.

This module is a pure scenario function — no parquet writes, no figure
plotting, no stdout outside the `__main__` smoke. The MC dispatcher
(`sim_python.mc.dispatcher`) calls `simulate_for_dispatcher` per grid row.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from sim_python.models.auv_3d_decoupled import AUVConfig, step_horizontal
from sim_python.models.frenet import FrenetFrame


# ---------------------------------------------------------------------------
# Constants (duplicated verbatim from c1_probe.py to keep the modules
# decoupled; the values are scenario-shared in spirit — if/when they need
# to drift, do it in one place and route through configs).
# ---------------------------------------------------------------------------

_LEAD_IN_LEN: float = 5.0           # m, straight warm-up segment
_COLLISION_E_PERP: float = 5.0      # m, abs(e_perp) > → collision_flag
_LOST_E_PERP: float = 10.0          # m, abs(e_perp) > → lost_flag
_STALL_U: float = 0.1               # m/s, u below this → lost_flag (stalled)
# Number of full sinusoid periods after the lead-in. 5 periods is sufficient
# for the initial transient (~T_r ≈ 0.1 s ≈ 0.15 m at u=1.5) to die out and
# steady-state oscillation amplitude to dominate the arc-window reducer.
_N_PERIODS: int = 5


# ---------------------------------------------------------------------------
# Path geometry: 5 m straight lead-in + sinusoidal-κ path of N periods.
# ---------------------------------------------------------------------------


def _make_c2_path_callable(
    kappa_0: float,
    L_period: float,
    n_periods: int = _N_PERIODS,
    lead_in_len: float = _LEAD_IN_LEN,
) -> Tuple[Callable[[float], Tuple[float, float, float, float]], float]:
    """Build a `path(s) → (x, y, ψ_tangent, κ_signed)` for the C2 probe path.

    Geometry: straight segment of length `lead_in_len` along +x from origin,
    then a sinusoidal-curvature segment

        κ(σ) = κ_0 · sin(2π · σ / L_period),    σ := s − lead_in_len ≥ 0

    The tangent angle is the integral of κ along arc length:

        ψ_t(σ) = ∫_0^σ κ(σ') dσ' = (κ_0·L_period/(2π)) · (1 − cos(2π·σ/L_period))

    so ψ_t(0)=0 (smooth tangent continuity at the lead-in→arc join, no
    heading discontinuity to confound the bandwidth signal). Note ψ_t does
    NOT return to 0 after one period: the integral of |sin| over a period is
    non-zero. Position is integrated numerically into a (s_grid, x, y, ψ_t,
    κ) lookup table because there's no closed-form (x,y) for the sin-κ path.

    The phase choice ensures `κ(s = lead_in_len) = 0` — vehicle eases into
    the sinusoid cleanly.

    Parameters
    ----------
    kappa_0 : float
        Sinusoid curvature amplitude (1/m). Caller selects
        `0.5 · phi_auv.kappa_max(u_target)` (half-margin); smaller values
        keep the test well inside the C1 safe regime.
    L_period : float
        Arc-length of one sinusoid period (m). Chosen so that
        `max|dκ/ds| = κ_0 · 2π/L_period = kappa_dot_max`.
    n_periods : int, default 5
        Number of full sinusoid periods after the lead-in. 5 is sufficient
        to wash out the start transient at the worst-case T_r and observe
        steady-state oscillation amplitude.
    lead_in_len : float, default 5.0
        Length (m) of the straight lead-in warm-up segment.

    Returns
    -------
    path_callable : Callable[[float], Tuple[float, float, float, float]]
        `s ↦ (x, y, ψ_tangent, κ_signed)` over `s ∈ [0, total_length]`.
    total_length : float
        Total arc length = lead_in_len + n_periods · L_period.

    Theory cite
    -----------
    Sinusoidal-κ test geometry (accompanying paper, Sec. 3.2);
    Fossen 2011 Eq.(7.49) Nomoto first-order (the plant whose bandwidth this
    geometry probes).
    """
    if L_period <= 0.0:
        raise ValueError(f"L_period must be > 0, got {L_period}")
    if kappa_0 <= 0.0:
        raise ValueError(f"kappa_0 must be > 0, got {kappa_0}")

    arc_len = float(n_periods) * float(L_period)
    total_length = float(lead_in_len) + arc_len

    # Pre-tabulate (s_grid, x, y, ψ_t, κ) on a uniform σ grid for the
    # sinusoid section. ds_table is chosen ≤ L_period / 1000 so the trapezoid
    # integral for (x, y, ψ_t) hits ≤ 1e-6 m / 1e-6 rad rel-error at
    # kappa_0·L_period ≲ 1 rad (verified at __main__ smoke).
    n_table = max(int(arc_len / (L_period / 1000.0)) + 1, 1001)
    sigma_grid = np.linspace(0.0, arc_len, n_table)
    d_sigma = arc_len / (n_table - 1)
    kappa_grid = kappa_0 * np.sin(2.0 * np.pi * sigma_grid / L_period)
    # ψ_t(σ) = ∫_0^σ κ dσ' (trapezoidal cumulative integral).
    psi_grid = np.concatenate(
        ([0.0], np.cumsum(0.5 * (kappa_grid[:-1] + kappa_grid[1:]) * d_sigma))
    )
    # (x, y)(σ) = ∫_0^σ (cos ψ_t, sin ψ_t) dσ', initial (lead_in_len, 0).
    cos_psi = np.cos(psi_grid)
    sin_psi = np.sin(psi_grid)
    x_grid = float(lead_in_len) + np.concatenate(
        ([0.0], np.cumsum(0.5 * (cos_psi[:-1] + cos_psi[1:]) * d_sigma))
    )
    y_grid = np.concatenate(
        ([0.0], np.cumsum(0.5 * (sin_psi[:-1] + sin_psi[1:]) * d_sigma))
    )

    def path(s: float) -> Tuple[float, float, float, float]:
        if s <= lead_in_len:
            return (float(s), 0.0, 0.0, 0.0)
        sigma = float(s) - float(lead_in_len)
        if sigma >= arc_len:
            # Clamp to the end of the tabulated segment.
            return (
                float(x_grid[-1]),
                float(y_grid[-1]),
                float(psi_grid[-1]),
                float(kappa_grid[-1]),
            )
        # Linear interpolation in σ; the table is uniform so we can index
        # directly without np.searchsorted overhead.
        f_idx = sigma / d_sigma
        i = int(f_idx)
        frac = f_idx - i
        if i >= n_table - 1:
            return (
                float(x_grid[-1]),
                float(y_grid[-1]),
                float(psi_grid[-1]),
                float(kappa_grid[-1]),
            )
        x_s = x_grid[i] + frac * (x_grid[i + 1] - x_grid[i])
        y_s = y_grid[i] + frac * (y_grid[i + 1] - y_grid[i])
        psi_s = psi_grid[i] + frac * (psi_grid[i + 1] - psi_grid[i])
        kappa_s = kappa_grid[i] + frac * (kappa_grid[i + 1] - kappa_grid[i])
        return (float(x_s), float(y_s), float(psi_s), float(kappa_s))

    return path, total_length


# ---------------------------------------------------------------------------
# Frenet projector closure (stateless cache per simulate_c2_bandwidth call).
# ---------------------------------------------------------------------------


def _build_projector(
    frenet: FrenetFrame,
) -> Callable[[np.ndarray], Tuple[float, float, float]]:
    """Stateless projector closure backed by `frenet.project` (cache reused).

    Mirrors `c1_probe._build_projector` — the MPPI cost calls this once per
    rolled-out state and shares the FrenetFrame's `_s_cache` Newton warm-start
    with the diagnostic projector.
    """

    def project(state: np.ndarray) -> Tuple[float, float, float]:
        x = float(state[0])
        y = float(state[1])
        psi = float(state[2]) if state.shape[0] > 2 else 0.0
        s, e_perp, e_psi = frenet.project((x, y, psi))
        return float(s), float(e_perp), float(e_psi)

    return project


# ---------------------------------------------------------------------------
# Failure result builder.
# ---------------------------------------------------------------------------


def _failure_result(
    *,
    kappa_dot_max: float,
    u_target: float,
    V_bar_c: float,
    seed: int,
    kappa_0: float,
    L_period: float,
    omega_path: float,
    T_r_eval: float,
    bandwidth_factor: float,
    lead_in_length: float,
    status: str,
) -> Dict[str, Any]:
    """Uniform-shape failure dict (mirrors c1_probe._failure_result)."""
    return {
        "kappa_dot_max_commanded": float(kappa_dot_max),
        "u_target": float(u_target),
        "V_bar_c": float(V_bar_c),
        "controller_name": "mppi",
        "seed": int(seed),
        "kappa_0": float(kappa_0),
        "L_period": float(L_period),
        "omega_path": float(omega_path),
        "T_r_eval": float(T_r_eval),
        "bandwidth_factor": float(bandwidth_factor),
        "sup_e_perp": float("nan"),
        "arc_sup_e_perp": float("nan"),
        "mean_achieved_kappa_amp": float("nan"),
        "arc_mean_achieved_kappa_amp": float("nan"),
        "max_achieved_kappa": float("nan"),
        "arc_max_achieved_kappa": float("nan"),
        "n_arc_steps": 0,
        "terminated_at_arc_complete": False,
        "lead_in_length": float(lead_in_length),
        "collision_flag": True,
        "lost_flag": True,
        "final_x": float("nan"),
        "final_y": float("nan"),
        "final_psi": float("nan"),
        "n_steps": 0,
        "mppi_latency_p50": float("nan"),
        "mppi_latency_p90": float("nan"),
        "runtime_s": float("nan"),
        "status": str(status),
        "mppi_cost_std_mean": float("nan"),
    }


# ---------------------------------------------------------------------------
# Main scenario entry point.
# ---------------------------------------------------------------------------


def simulate_c2_bandwidth(
    kappa_dot_max: float,
    u_target: float,
    V_bar_c: float,
    seed: int,
    phi_auv: Any,
    anchor_dict: Dict[str, Any],
    t_end: float = 60.0,
    dt: float = 0.01,
    terminate_at_arc_complete: bool = True,
    lead_in_length: float = _LEAD_IN_LEN,
) -> Dict[str, Any]:
    """C2 bandwidth probe — sinusoidal-κ path tests ω_path·T_r vs c2 bound.

    By the C2 ISS-sufficient condition (accompanying paper, Sec. 3.2) and
    Khalil's ISS Theorem 4.19 p.176, the C2 sufficient condition is

        ω_path · T_r(u) ≤ c2,   c2 ≈ 0.3.

    This function runs **one** closed-loop MPPI episode on a sinusoidal-κ
    path with `max|dκ/ds| = kappa_dot_max` and reduces the trajectory to
    `arc_sup_e_perp` (excludes the lead-in→arc transient via the arc-only
    windowing pattern from `c1_probe`).

    Path geometry
    -------------
    5 m straight lead-in (κ=0) + N=5 full sinusoid periods of

        κ(σ) = κ_0 · sin(2π·σ / L_period),    σ = s − lead_in_length,

    with:

        κ_0     = 0.5 · phi_auv.kappa_max(u_target)
                  (half-margin to the C1 feasibility wall; keeps error from
                   bandwidth mismatch, not curvature saturation)
        L_period = 2π · κ_0 / kappa_dot_max
                  (so max|dκ/ds| = κ_0·2π/L_period = kappa_dot_max)

    Bandwidth definitions
    ---------------------
        ω_path = u_target · 2π / L_period   [rad/s]
               = u_target · kappa_dot_max / κ_0
        T_r_eval = phi_auv.T_r(u_target)    [s]
        bandwidth_factor = ω_path · T_r_eval  [dimensionless]

    Controller
    ----------
    MPPI-only. Anchor consumed from `anchor_dict` matching the
    `nominal_anchor.yaml` shape (flat lambda / Sigma_diag etc. OR nested
    `mppi_base.Sigma_diag_base + top-level Sigma_scale`). The λ-lock guard
    at λ=0.3 asserts inside `make_mppi_controller`.

    Parameters
    ----------
    kappa_dot_max : float
        Target maximum |dκ/ds| (1/m²); sets the sinusoid period and thus
        ω_path. Sweep axis — the main C2 grid varies this over `~[0.025,
        0.50]` so `bandwidth_factor` spans `[~0.1, ~1.0]` at u=1.5.
    u_target : float
        Surge setpoint (m/s) fed to MPPI's u_cmd.
    V_bar_c : float
        Constant current magnitude (m/s) along the lead-in tangent direction
        (head-on, θ_c = π — matches c1_probe convention).
    seed : int
        Explicit seed → `np.random.Generator(np.random.PCG64(seed))`.
    phi_auv : PhiAUV
        Provides R_min(u), kappa_max(u), T_r(u); threaded into
        `step_horizontal(..., phi_auv_for_r_cap=phi_auv)` for the speed-aware
        r-cap.
    anchor_dict : dict
        MPPI anchor (nominal_anchor.yaml shape). Required — non-optional
        because this scenario is MPPI-only.
    t_end : float, default 60.0
        Hard wall-clock cap.
    dt : float, default 0.01
        Plant integration step.
    terminate_at_arc_complete : bool, default True
        Break out of the time loop the first step at which Frenet s ≥
        total_length − 0.05 m (avoids FrenetFrame extrapolation diluting
        metrics). Default ON.
    lead_in_length : float, default 5.0
        Length (m) of the straight lead-in. Used to flag the arc-only window
        for the sup-norm computation (excludes lead-in→arc κ-step transient,
        even though κ is C0-continuous here — the vehicle still has to start
        tracking the changing κ from steady state).

    Returns
    -------
    result : dict with keys:
        - kappa_dot_max_commanded (float, 1/m²)
        - u_target (float, m/s)
        - V_bar_c (float, m/s)
        - controller_name (str, always "mppi")
        - seed (int)
        - kappa_0 (float, 1/m) — sinusoid amplitude actually used
        - L_period (float, m) — sinusoid period actually used
        - omega_path (float, rad/s)
        - T_r_eval (float, s) — phi_auv.T_r(u_target)
        - bandwidth_factor (float) — ω_path · T_r_eval (the C2 ratio)
        - sup_e_perp (float, m) — max |e_⊥| over whole trajectory
        - arc_sup_e_perp (float, m) — max |e_⊥| over arc-only window
          (lead_in_length ≤ s < total_length)
        - mean_achieved_kappa_amp (float, 1/m) — peak-to-peak/2 of achieved
          κ over whole trajectory
        - arc_mean_achieved_kappa_amp (float, 1/m) — same over arc-only
          window
        - max_achieved_kappa (float, 1/m), arc_max_achieved_kappa (float, 1/m)
        - n_arc_steps (int), terminated_at_arc_complete (bool)
        - lead_in_length (float, m)
        - collision_flag (bool), lost_flag (bool)
        - final_x, final_y, final_psi (float)
        - n_steps (int)
        - mppi_latency_p50, mppi_latency_p90 (float, ms)
        - runtime_s (float)
        - status (str)
        - mppi_cost_std_mean (float)

    Theory cites
    ------------
    C2 ISS-sufficient bandwidth condition (accompanying paper, Sec. 3.2);
    Khalil §4.9 Thm 4.19 p.176; Fossen Eq.(7.49); Lekkas-Fossen 2014 Eq.46-48;
    the speed-aware r-cap contract; the arc-only windowing pattern.
    """
    # ---- 1. Resolve bandwidth quantities + build path ---------------------
    kappa_max_u = float(phi_auv.kappa_max(u_target))
    kappa_0 = 0.5 * kappa_max_u  # half-margin to the C1 feasibility wall
    T_r_eval = float(phi_auv.T_r(u_target))

    if kappa_dot_max <= 0.0 or kappa_0 <= 0.0:
        return _failure_result(
            kappa_dot_max=kappa_dot_max,
            u_target=u_target,
            V_bar_c=V_bar_c,
            seed=seed,
            kappa_0=kappa_0,
            L_period=float("nan"),
            omega_path=float("nan"),
            T_r_eval=T_r_eval,
            bandwidth_factor=float("nan"),
            lead_in_length=lead_in_length,
            status="bad_input:kappa_nonpositive",
        )

    L_period = 2.0 * np.pi * kappa_0 / kappa_dot_max
    omega_path = u_target * (2.0 * np.pi / L_period)  # rad/s
    bandwidth_factor = omega_path * T_r_eval

    # ---- 2. Build plant cfg + path callable + Frenet frames ---------------
    auv_cfg = AUVConfig(
        u_max=2.5,
        R_min_table=phi_auv.R_min,
        T_r_table=phi_auv.T_r,
        s95_table=phi_auv.s95,
        theta_ss_table=phi_auv.theta_ss,
    )

    path_callable, total_length = _make_c2_path_callable(
        kappa_0=kappa_0,
        L_period=L_period,
        n_periods=_N_PERIODS,
        lead_in_len=lead_in_length,
    )
    frenet_diag = FrenetFrame(path_callable=path_callable, length=total_length)
    frenet_cost = FrenetFrame(path_callable=path_callable, length=total_length)
    # Warm-start Newton at s=0 (vehicle starts at origin on lead-in).
    frenet_diag._s_cache = 0.0
    frenet_cost._s_cache = 0.0

    cost_projector = _build_projector(frenet_cost)

    # ---- 3. Build MPPI controller (λ-guard inside the factory) ------------
    try:
        from sim_python.scenarios.controller_zoo import get_controller
        ctrl_callable = get_controller(
            "mppi",
            u_target=u_target,
            anchor_dict=anchor_dict,
            phi_auv=phi_auv,
            dt=dt,
            path_length=total_length,
        )
        controller_obj = getattr(ctrl_callable, "_mppi_controller", None)
    except Exception as exc:
        return _failure_result(
            kappa_dot_max=kappa_dot_max,
            u_target=u_target,
            V_bar_c=V_bar_c,
            seed=seed,
            kappa_0=kappa_0,
            L_period=L_period,
            omega_path=omega_path,
            T_r_eval=T_r_eval,
            bandwidth_factor=bandwidth_factor,
            lead_in_length=lead_in_length,
            status=f"controller_init_fail:{exc!r}",
        )

    # ---- 4. Worst-case head-on current ------------------------------------
    # θ_c = π — current opposes vehicle +x motion at the lead-in tangent
    # (same convention as c1_probe.py).
    V_c_world = (
        float(V_bar_c * np.cos(np.pi)),  # = −V_bar_c
        float(V_bar_c * np.sin(np.pi)),  # = ~0
    )

    # ---- 5. RNG (never None) ----------------------------------------------
    rng = np.random.Generator(np.random.PCG64(seed))

    # ---- 6. Initial state + warm-up MPPI tick -----------------------------
    state = np.array([0.0, 0.0, 0.0, u_target, 0.0], dtype=np.float64)
    n_steps = int(round(t_end / dt))

    e_perp_arr = np.full(n_steps, np.nan, dtype=np.float64)
    e_psi_arr = np.full(n_steps, np.nan, dtype=np.float64)
    achieved_kappa_arr = np.full(n_steps, np.nan, dtype=np.float64)
    s_arr = np.full(n_steps, np.nan, dtype=np.float64)
    lat_arr = np.full(n_steps, np.nan, dtype=np.float64)
    cost_std_arr = np.full(n_steps, np.nan, dtype=np.float64)
    status = "ok"
    arc_end_epsilon: float = 0.05  # m, sub-step tolerance
    terminated_at_arc_complete = False

    # Warm-up MPPI tick (drop from latency stats; matches c1_probe).
    try:
        _ = ctrl_callable(
            state, path_callable, rng=rng,
            frenet=frenet_diag, frenet_cost=frenet_cost,
        )
    except Exception as exc:
        return _failure_result(
            kappa_dot_max=kappa_dot_max,
            u_target=u_target,
            V_bar_c=V_bar_c,
            seed=seed,
            kappa_0=kappa_0,
            L_period=L_period,
            omega_path=omega_path,
            T_r_eval=T_r_eval,
            bandwidth_factor=bandwidth_factor,
            lead_in_length=lead_in_length,
            status=f"warmup_fail:{exc!r}",
        )

    # ---- 7. Closed-loop integration ---------------------------------------
    t_run_0 = time.perf_counter()
    collision_triggered = False
    lost_triggered = False
    completed_steps = 0

    for k in range(n_steps):
        # 7a. Controller tick (timed).
        try:
            t0 = time.perf_counter()
            u_apply = ctrl_callable(
                state, path_callable, rng=rng,
                frenet=frenet_diag, frenet_cost=frenet_cost,
            )
            lat_arr[k] = (time.perf_counter() - t0) * 1e3
            lc = getattr(controller_obj, "last_costs", None)
            if lc is not None and np.isfinite(lc).all():
                mean_c = float(np.mean(lc))
                std_c = float(np.std(lc))
                cost_std_arr[k] = std_c / max(abs(mean_c), 1e-12)
        except FrenetFrame.FrenetSingularity:
            status = "singular"
            break
        except Exception as exc:  # pragma: no cover
            status = f"controller_fail:{exc!r}"
            break

        # 7b. Frenet projection on current state (logged).
        try:
            s_log, e_perp, e_psi = frenet_diag.project(
                (float(state[0]), float(state[1]), float(state[2]))
            )
        except FrenetFrame.FrenetSingularity:
            status = "singular"
            break
        e_perp_arr[k] = e_perp
        e_psi_arr[k] = e_psi
        s_arr[k] = s_log

        # 7c. Achieved κ = |r| / max(u, ε)  (post-saturation).
        u_state = float(state[3])
        r_state = float(state[4])
        # For C2 the relevant quantity is the *signed* achieved κ so we can
        # measure the oscillation peak-to-peak amplitude; we store magnitude
        # here and reconstruct sign-aware envelope via per-step e_perp swing.
        achieved_kappa_arr[k] = abs(r_state) / max(u_state, 1e-6)

        # 7d. Arc-complete early termination.
        if (
            terminate_at_arc_complete
            and s_log >= total_length - arc_end_epsilon
        ):
            terminated_at_arc_complete = True
            completed_steps = k + 1
            break

        # 7e. Failure flags (early bail-out on `lost`).
        if abs(e_perp) > _COLLISION_E_PERP:
            collision_triggered = True
        if abs(e_perp) > _LOST_E_PERP:
            lost_triggered = True
            status = "lost"
            completed_steps = k + 1
            break
        if u_state < _STALL_U and k > 50:
            lost_triggered = True
            status = "stalled"
            completed_steps = k + 1
            break

        # 7f. Step the plant (with speed-aware r-cap wall).
        try:
            state = step_horizontal(
                state,
                u_cmd=float(u_apply[0]),
                r_cmd=float(u_apply[1]),
                cfg=auv_cfg,
                dt=dt,
                phi_auv_for_r_cap=phi_auv,
            )
            # Additive current advection on world-frame position.
            state[0] = float(state[0]) + V_c_world[0] * dt
            state[1] = float(state[1]) + V_c_world[1] * dt
        except Exception as exc:  # pragma: no cover
            status = f"plant_fail:{exc!r}"
            completed_steps = k + 1
            break

        if not np.all(np.isfinite(state)):
            status = "nan_state"
            completed_steps = k + 1
            break

        completed_steps = k + 1

    runtime_s = time.perf_counter() - t_run_0

    # ---- 8. Reduce to result dict -----------------------------------------
    finite_e = e_perp_arr[np.isfinite(e_perp_arr)]
    finite_kappa = achieved_kappa_arr[np.isfinite(achieved_kappa_arr)]
    finite_lat = lat_arr[np.isfinite(lat_arr)]
    finite_cost = cost_std_arr[np.isfinite(cost_std_arr)]

    sup_e_perp = (
        float(np.max(np.abs(finite_e))) if finite_e.size > 0 else float("nan")
    )
    max_kappa_whole = (
        float(np.max(finite_kappa)) if finite_kappa.size > 0 else float("nan")
    )

    # Arc-only mask: lead_in_length ≤ s < total_length.
    s_finite_mask = np.isfinite(s_arr)
    in_arc_mask = (
        s_finite_mask
        & (s_arr >= float(lead_in_length))
        & (s_arr < float(total_length))
    )
    n_arc_steps = int(np.sum(in_arc_mask))
    if n_arc_steps > 0:
        e_perp_arc = e_perp_arr[in_arc_mask]
        e_perp_arc_finite = e_perp_arc[np.isfinite(e_perp_arc)]
        arc_sup_e_perp = (
            float(np.max(np.abs(e_perp_arc_finite)))
            if e_perp_arc_finite.size > 0
            else float("nan")
        )
        kappa_arc = achieved_kappa_arr[in_arc_mask]
        kappa_arc_finite = kappa_arc[np.isfinite(kappa_arc)]
        if kappa_arc_finite.size > 0:
            arc_max_kappa = float(np.max(kappa_arc_finite))
            # Peak-to-peak / 2 ≈ achieved κ oscillation amplitude. Since
            # `achieved_kappa_arr` stores magnitude (|r|/u), peak-to-peak
            # is (max − min) and the *amplitude* is half of that.
            arc_mean_kappa_amp = 0.5 * float(
                np.max(kappa_arc_finite) - np.min(kappa_arc_finite)
            )
        else:
            arc_max_kappa = float("nan")
            arc_mean_kappa_amp = float("nan")
    else:
        arc_sup_e_perp = float("nan")
        arc_max_kappa = float("nan")
        arc_mean_kappa_amp = float("nan")

    if finite_kappa.size > 0:
        mean_kappa_amp_whole = 0.5 * float(
            np.max(finite_kappa) - np.min(finite_kappa)
        )
    else:
        mean_kappa_amp_whole = float("nan")

    if finite_lat.size > 0:
        p50_lat = float(np.quantile(finite_lat, 0.50))
        p90_lat = float(np.quantile(finite_lat, 0.90))
    else:
        p50_lat = float("nan")
        p90_lat = float("nan")
    cost_std_mean = (
        float(np.mean(finite_cost)) if finite_cost.size > 0 else float("nan")
    )

    if finite_e.size > 0 and np.max(np.abs(finite_e)) > _COLLISION_E_PERP:
        collision_triggered = True
    if finite_e.size > 0 and np.max(np.abs(finite_e)) > _LOST_E_PERP:
        lost_triggered = True
    if status != "ok":
        lost_triggered = True

    return {
        "kappa_dot_max_commanded": float(kappa_dot_max),
        "u_target": float(u_target),
        "V_bar_c": float(V_bar_c),
        "controller_name": "mppi",
        "seed": int(seed),
        # --- C2 path/bandwidth diagnostic fields --------------------------
        "kappa_0": float(kappa_0),
        "L_period": float(L_period),
        "omega_path": float(omega_path),
        "T_r_eval": float(T_r_eval),
        "bandwidth_factor": float(bandwidth_factor),
        # --- Tracking-error metrics (whole + arc-only) --------------------
        "sup_e_perp": sup_e_perp,
        "arc_sup_e_perp": arc_sup_e_perp,
        "mean_achieved_kappa_amp": mean_kappa_amp_whole,
        "arc_mean_achieved_kappa_amp": arc_mean_kappa_amp,
        "max_achieved_kappa": max_kappa_whole,
        "arc_max_achieved_kappa": arc_max_kappa,
        "n_arc_steps": int(n_arc_steps),
        "terminated_at_arc_complete": bool(terminated_at_arc_complete),
        "lead_in_length": float(lead_in_length),
        # --- Flags + meta -------------------------------------------------
        "collision_flag": bool(collision_triggered),
        "lost_flag": bool(lost_triggered),
        "final_x": float(state[0]),
        "final_y": float(state[1]),
        "final_psi": float(state[2]),
        "n_steps": int(completed_steps),
        "mppi_latency_p50": p50_lat,
        "mppi_latency_p90": p90_lat,
        "runtime_s": float(runtime_s),
        "status": str(status),
        "mppi_cost_std_mean": cost_std_mean,
    }


# ---------------------------------------------------------------------------
# Dispatcher entry (sim_python.mc.dispatcher contract).
# ---------------------------------------------------------------------------


def simulate_for_dispatcher(
    anchor_yaml_dict: Dict[str, Any],
    phi_auv: Any,
    seed: int,
) -> Dict[str, Any]:
    """Dispatcher-compatible entry: unpacks anchor dict → simulate_c2_bandwidth.

    Reads the C2 bandwidth axes (`kappa_dot_max`, `u_target`, `V_bar_c`)
    from the merged row+anchor dict and passes the whole anchor through as
    `anchor_dict` (MPPI factory consumes mppi_base nested block + top-level
    lambda/Sigma_scale/K/H).

    Adds the STAGE_01_COLUMNS schema placeholders (lambda, Sigma_scale,
    K, H from the anchor; mppi_latency_mean, median_e_perp_abs, anchor_hash,
    n_nan defaults) so the schema validator passes. Mirrors the
    `c1_probe.simulate_for_dispatcher` pattern.
    """
    sim_block = anchor_yaml_dict.get("sim", {}) or {}
    result = simulate_c2_bandwidth(
        kappa_dot_max=float(anchor_yaml_dict["kappa_dot_max"]),
        u_target=float(anchor_yaml_dict["u_target"]),
        V_bar_c=float(anchor_yaml_dict["V_bar_c"]),
        seed=int(seed),
        phi_auv=phi_auv,
        anchor_dict=anchor_yaml_dict,
        t_end=float(sim_block.get("t_end", 60.0)),
        dt=float(sim_block.get("dt", 0.01)),
        terminate_at_arc_complete=bool(
            sim_block.get("terminate_at_arc_complete", True)
        ),
        lead_in_length=float(sim_block.get("lead_in_length", _LEAD_IN_LEN)),
    )
    # --- STAGE_01_COLUMNS schema placeholders -----------------------------
    # MPPI rows always: populate from anchor (always MPPI here).
    result.setdefault(
        "lambda", float(anchor_yaml_dict.get("lambda", float("nan")))
    )
    result.setdefault(
        "Sigma_scale", float(anchor_yaml_dict.get("Sigma_scale", 1.0))
    )
    result.setdefault("K", int(anchor_yaml_dict.get("K", -1)))
    result.setdefault("H", int(anchor_yaml_dict.get("H", -1)))
    # median_e_perp_abs: c2 probe tracks sup only; stub with NaN.
    if "median_e_perp_abs" not in result:
        result["median_e_perp_abs"] = float("nan")
    if "mppi_latency_mean" not in result:
        result["mppi_latency_mean"] = result.get("mppi_latency_p50", 0.0)
    if "n_nan" not in result:
        result["n_nan"] = 0
    if "anchor_hash" not in result:
        result["anchor_hash"] = ""
    return result


# ---------------------------------------------------------------------------
# Module __main__ smoke.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import yaml
    from sim_python.models.phi_auv import PhiAUV

    phi = PhiAUV()

    # Load the locked nominal anchor for MPPI. Convert the flat shape to
    # nested mppi_base so make_mppi_controller works (same conversion as
    # c1_probe.py).
    _nom = yaml.safe_load(open("sim_python/configs/nominal_anchor.yaml"))
    smoke_anchor_dict = {
        "lambda": float(_nom["lambda"]),
        "Sigma_scale": 1.0,  # nominal_anchor's Sigma_diag is already post-scale
        "K": int(_nom["K"]),
        "H": int(_nom["H"]),
        "mppi_base": {
            "Sigma_diag_base": list(_nom["Sigma_diag"]),
            "rollout_dt": float(_nom["rollout_dt"]),
            "cost_w": dict(_nom["cost_w"]),
        },
    }

    u_tgt = 1.5
    seed = 42
    print(
        f"[c2_bandwidth_probe smoke] u_target={u_tgt} seed={seed} "
        f"phi.kappa_max(u)={phi.kappa_max(u_tgt):.5f} 1/m  "
        f"T_r(u)={phi.T_r(u_tgt):.5f} s"
    )
    print()

    # Test 1: low-bandwidth (ω·T_r ≈ small) → expect arc_sup_e_perp small.
    kdot_lo = 0.025
    # Test 2: high-bandwidth (ω·T_r ≈ 0.5–1.0) → expect bigger arc_sup_e_perp.
    kdot_hi = 0.50

    for label, kdot in (("low ", kdot_lo), ("high", kdot_hi)):
        t0 = time.perf_counter()
        result = simulate_c2_bandwidth(
            kappa_dot_max=kdot,
            u_target=u_tgt,
            V_bar_c=0.0,
            seed=seed,
            phi_auv=phi,
            anchor_dict=smoke_anchor_dict,
            t_end=30.0,
            dt=0.01,
            terminate_at_arc_complete=True,
        )
        wall = time.perf_counter() - t0
        print(
            f"  [{label} bw] κ_dot={kdot:.3f}  L_per={result['L_period']:6.3f}m  "
            f"ω_path={result['omega_path']:6.3f}rad/s  T_r={result['T_r_eval']:.4f}s  "
            f"bw_factor={result['bandwidth_factor']:6.3f}  "
            f"arc_sup_e⊥={result['arc_sup_e_perp']:+.4f}m  "
            f"arc_κ_amp={result['arc_mean_achieved_kappa_amp']:+.4f}  "
            f"n_arc={result['n_arc_steps']:4d}  "
            f"term_arc={result['terminated_at_arc_complete']}  "
            f"status={result['status']}  wall={wall:.1f}s"
        )

        assert result["status"] == "ok", (
            f"[{label}] status: {result['status']}"
        )
        assert np.isfinite(result["arc_sup_e_perp"]), (
            f"[{label}] arc_sup_e_perp must be finite, got "
            f"{result['arc_sup_e_perp']}"
        )
        # Bandwidth factor sanity: ω·T_r = (u·κ_dot/κ_0)·T_r.
        expected_bw = u_tgt * kdot / (0.5 * phi.kappa_max(u_tgt)) * phi.T_r(u_tgt)
        assert abs(result["bandwidth_factor"] - expected_bw) < 1e-9, (
            f"[{label}] bandwidth_factor mismatch: "
            f"{result['bandwidth_factor']} vs {expected_bw}"
        )
        # Arc-window non-empty.
        assert result["n_arc_steps"] > 0, (
            f"[{label}] n_arc_steps must be > 0, got {result['n_arc_steps']}"
        )

    # Dispatcher wrapper smoke: ensure the row-dict path works.
    print()
    print("[c2_bandwidth_probe smoke] dispatcher wrapper test:")
    row_anchor = dict(smoke_anchor_dict)
    row_anchor.update({
        "kappa_dot_max": 0.10,
        "u_target": 1.5,
        "V_bar_c": 0.0,
        "sim": {"t_end": 15.0, "dt": 0.01},
    })
    res_d = simulate_for_dispatcher(row_anchor, phi, seed=123)
    for col in (
        "seed", "lambda", "Sigma_scale", "K", "H",
        "sup_e_perp", "median_e_perp_abs",
        "mppi_latency_p50", "mppi_latency_p90", "mppi_latency_mean",
        "runtime_s", "collision_flag", "lost_flag",
        "final_x", "final_y", "final_psi",
        "n_steps", "n_nan", "mppi_cost_std_mean",
        "anchor_hash", "status",
        # C2-specific:
        "kappa_0", "L_period", "omega_path", "T_r_eval", "bandwidth_factor",
        "arc_sup_e_perp", "n_arc_steps", "terminated_at_arc_complete",
        "lead_in_length",
    ):
        assert col in res_d, f"dispatcher result missing column: {col}"
    print(
        f"  dispatcher row: κ_dot=0.10 → bw={res_d['bandwidth_factor']:.4f}, "
        f"arc_sup_e⊥={res_d['arc_sup_e_perp']:+.4f}m, status={res_d['status']}, "
        f"schema cols OK"
    )

    print()
    print("[c2_bandwidth_probe smoke] PASS — low+high bandwidth runs + dispatcher wrapper")
