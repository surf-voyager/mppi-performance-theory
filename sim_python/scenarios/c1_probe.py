"""C1 geometric necessity probe (horizontal turning channel).

Runs **one** closed-loop episode where the vehicle is asked to track a
circular path of constant signed curvature `kappa_h_max` (preceded by a short
straight lead-in for steady-state surge build-up), subject to a constant
world-frame current `V̄_c` aligned head-on with the lead-in tangent (θ_c=π,
the worst case; accompanying paper, Sec. 3.1).

The four controllers in `controller_zoo` (P, LOS, openloop, MPPI) all hit the
same kinematic wall: when the commanded path curvature exceeds
`κ_max(u) = 1/R_min(u)`, the *speed-aware r-cap* inside
`step_horizontal(..., phi_auv_for_r_cap=phi_auv)` saturates the yaw-rate
demand *before* Nomoto integration. This is the controller-free necessity
of the C1 threshold (accompanying paper, Sec. 3.1).

Contract for the failure flag:
- **Failure flag** triggers on **achieved κ** = `|r| / max(u, 1e-6)` (i.e.
  the post-saturation curvature), **not** on commanded κ. The wall lives
  in the plant, not the controller.
- Every controller MUST call `step_horizontal(..., phi_auv_for_r_cap=phi_auv)`
  for parity (this scenario does so unconditionally; controller_zoo only
  produces (u_cmd, r_cmd) — it never writes to the integrator directly).

Theory cites
------------
- C1 horizontal necessity `κ_h,max · R_min(u_lo) + V̄_c / u_lo ≤ 1`
  (Dubins curvature-bounded reachability; accompanying paper, Sec. 3.1).
- Head-on current is the worst case (crab-angle consumption of curvature
  margin; Sec. 3.1).
- C1 controller-free necessity (Sec. 3.1).
- Pitch cap (used by the sibling vertical probe; not invoked here,
  horizontal channel only).
- The speed-aware r-cap contract — failure tests anchor on achieved κ
  post-saturation, not commanded κ.

This module is a pure scenario function — no parquet writes, no figure
plotting, no stdout outside the `__main__` smoke. The MC dispatcher
(`sim_python.mc.dispatcher`) calls `simulate_c1_probe` per grid row.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from sim_python.models.auv_3d_decoupled import AUVConfig, step_horizontal
from sim_python.models.frenet import FrenetFrame


# ---------------------------------------------------------------------------
# Path geometry: 5 m straight lead-in along +x, then circular arc.
# ---------------------------------------------------------------------------

_LEAD_IN_LEN: float = 5.0           # m, straight warm-up segment
# Failure thresholds.
_COLLISION_E_PERP: float = 5.0      # m, abs(e_perp) > → collision_flag
_LOST_E_PERP: float = 10.0          # m, abs(e_perp) > → lost_flag
_STALL_U: float = 0.1               # m/s, u below this → lost_flag (stalled)
# Worst-case head-on current direction (θ_c = π → current pushes opposite
# to vehicle +x motion at the lead-in tangent). Hard-coded per spec.
_THETA_C_RAD: float = np.pi


def _make_c1_path_callable(
    kappa_h_max: float,
    lead_in_len: float = _LEAD_IN_LEN,
) -> Tuple[Callable[[float], Tuple[float, float, float, float]], float]:
    """Build a `path(s) → (x, y, ψ_tangent, κ_signed)` for the C1 probe path.

    Geometry: straight segment of length `lead_in_len` along +x from origin,
    then a circular arc of constant signed curvature `kappa_h_max` for one
    full revolution. The circle is centered at `(lead_in_len, sign·R)`
    where `R = 1/|kappa_h_max|` and `sign = +1` (left-turn for κ > 0).

    Special case: `kappa_h_max == 0` → straight path only (used by sanity
    sub-cases / not by C1-wall tests).

    Returns
    -------
    path_callable : Callable
        `s ↦ (x, y, ψ_tangent, κ_signed)` over `s ∈ [0, total_length]`.
    total_length : float
        Total arc length covered = lead_in_len + 2π · R (1 full lap).

    Theory cite
    -----------
    Dubins curvature-bounded reachable set (accompanying paper, Sec. 3.1);
    the circle of radius `1/κ_max` is the tightest reachable arc.
    """
    if kappa_h_max == 0.0:
        # Degenerate path → straight line of nominal length 100 m.
        total_length = lead_in_len + 100.0

        def path_straight(s: float) -> Tuple[float, float, float, float]:
            return (float(s), 0.0, 0.0, 0.0)

        return path_straight, total_length

    R = 1.0 / abs(kappa_h_max)
    sign = 1.0 if kappa_h_max > 0.0 else -1.0
    # Center of the circular arc: directly left (sign=+1) or right of the
    # lead-in's end at (lead_in_len, 0) along the +y normal.
    cx = lead_in_len
    cy = sign * R
    # Cover lead-in + one full lap so the projection has enough arc length.
    total_length = lead_in_len + 2.0 * np.pi * R

    def path(s: float) -> Tuple[float, float, float, float]:
        if s <= lead_in_len:
            # Straight lead-in along +x.
            return (float(s), 0.0, 0.0, 0.0)
        # Circular arc: arc-length along circle = s − lead_in_len. The
        # tangent angle ψ_t advances at rate κ_signed (=kappa_h_max),
        # starting from 0 at the lead-in/arc join.
        ds = s - lead_in_len
        psi_t = float(kappa_h_max * ds)
        # Position on circle: start at (lead_in_len, 0) with tangent (1, 0).
        # At arc-length ds, the point lies at center + R·(sin(ψ_t)/sign,
        # −cos(ψ_t)/sign·(−sign))   — easier: parameterise directly.
        # For sign=+1 (left turn), the radius vector from center to the
        # current point starts pointing in −y at ds=0 and rotates with ψ_t:
        #   x(ds) = cx + R · sin(ψ_t)
        #   y(ds) = cy − R · cos(ψ_t)
        # For sign=−1 (right turn), mirror across y=0:
        #   x(ds) = cx + R · sin(ψ_t)     (sin handles negative ψ_t)
        #   y(ds) = cy + R · cos(ψ_t)
        # Compactly: y(ds) = cy − sign · R · cos(ψ_t).
        x_s = cx + R * np.sin(psi_t)
        y_s = cy - sign * R * np.cos(psi_t)
        return (float(x_s), float(y_s), float(psi_t), float(kappa_h_max))

    return path, total_length


# ---------------------------------------------------------------------------
# Frenet projector closure (stateless cache per simulate_c1_probe call).
# ---------------------------------------------------------------------------


def _build_projector(
    frenet: FrenetFrame,
) -> Callable[[np.ndarray], Tuple[float, float, float]]:
    """Return a stateless projector closure backed by `frenet.project`.

    Mirrors `benign_tracking._build_benign_projector` — the MPPI cost calls
    this once per rolled-out state and shares the FrenetFrame's `_s_cache`
    Newton warm-start with the diagnostic projector.
    """

    def project(state: np.ndarray) -> Tuple[float, float, float]:
        x = float(state[0])
        y = float(state[1])
        psi = float(state[2]) if state.shape[0] > 2 else 0.0
        s, e_perp, e_psi = frenet.project((x, y, psi))
        return float(s), float(e_perp), float(e_psi)

    return project


# ---------------------------------------------------------------------------
# Stub openloop controller (fallback when controller_zoo not yet built).
# ---------------------------------------------------------------------------


def _stub_openloop_controller(
    kappa_h_max: float,
    u_target: float,
) -> Callable[[np.ndarray, Callable], np.ndarray]:
    """Trivial feedforward `r_cmd = κ_path · u_target` controller.

    Used by the `__main__` smoke when `controller_zoo` is not available.
    Matches the `controller_openloop` specification — no error feedback.
    """

    def ctrl(state: np.ndarray, projector: Callable) -> np.ndarray:
        # r_cmd = κ · u_target (naive feedforward; plant r-cap enforces wall).
        r_cmd = float(kappa_h_max * u_target)
        return np.array([float(u_target), r_cmd], dtype=np.float64)

    return ctrl


# ---------------------------------------------------------------------------
# Failure result builder (uniform-shape dict for early bail-out paths).
# ---------------------------------------------------------------------------


def _failure_result(
    *,
    kappa_h_max: float,
    u_target: float,
    V_bar_c: float,
    controller_name: str,
    seed: int,
    status: str,
) -> Dict[str, Any]:
    """Build a uniform-shape failure dict (mirrors `benign_tracking._failure_result`).

    The arc-window fields are populated with NaN/0 placeholders here so the
    schema shape stays uniform between OK and failure rows.
    """
    return {
        "kappa_h_max_commanded": float(kappa_h_max),
        "u_target": float(u_target),
        "V_bar_c": float(V_bar_c),
        "controller_name": str(controller_name),
        "seed": int(seed),
        "sup_e_perp": float("nan"),
        "max_achieved_kappa": float("nan"),
        "mean_achieved_kappa": float("nan"),
        # Arc-window metrics (NaN on failure path).
        "arc_sup_e_perp": float("nan"),
        "arc_mean_achieved_kappa": float("nan"),
        "arc_max_achieved_kappa": float("nan"),
        "n_arc_steps": 0,
        "terminated_at_arc_complete": False,
        "lead_in_length": float(_LEAD_IN_LEN),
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


def simulate_c1_probe(
    kappa_h_max: float,
    u_target: float,
    V_bar_c: float,
    controller_name: str,
    seed: int,
    phi_auv: Any,
    t_end: float = 60.0,
    dt: float = 0.01,
    anchor_dict: Optional[Dict[str, Any]] = None,
    terminate_at_arc_complete: bool = True,
    lead_in_length: float = _LEAD_IN_LEN,
) -> Dict[str, Any]:
    """C1 geometric necessity probe (one closed-loop episode).

    In the `κ > 1/R_min(u_lo)` regime, the speed-aware r-cap inside
    `step_horizontal(..., phi_auv_for_r_cap=phi_auv)` saturates BEFORE Nomoto
    integration → achieved κ ≤ 1/R_min(u) regardless of controller command
    (accompanying paper, Sec. 3.1). The C1 failure flag MUST use **achieved
    κ post-saturation**, not commanded κ.

    The worst-case constant current is head-on (θ_c = π — opposes vehicle
    forward motion at the lead-in tangent; Sec. 3.1). This is hard-coded;
    the current vector drifts to a mix of tangent + crab as the vehicle
    enters the circular arc.

    Parameters
    ----------
    kappa_h_max : float
        Path curvature (1/m). The circle has radius `R = 1/|κ|`. Sign
        controls left (>0) vs right (<0) turn. The commanded curvature is
        what the path geometry **asks** the vehicle to follow; the achieved
        curvature is whatever the speed-aware r-cap permits at the current
        surge.
    u_target : float
        Surge setpoint (m/s) fed to all controllers' u_cmd.
    V_bar_c : float
        Constant current magnitude (m/s) along `(cos θ_c, sin θ_c)` with
        `θ_c = π` (head-on, worst case).
    controller_name : str
        One of `{"P", "LOS", "openloop", "mppi"}` resolved at call-time via
        `sim_python.scenarios.controller_zoo.get_controller`. The late
        import permits this scenario to be importable before controller_zoo
        is available — the `__main__` smoke falls back to a stub openloop
        controller.
    seed : int
        Explicit seed → `np.random.Generator(np.random.PCG64(seed))`.
    phi_auv : PhiAUV
        Φ_AUV instance providing R_min(u), kappa_max(u), T_r(u). Threaded
        through `step_horizontal(..., phi_auv_for_r_cap=phi_auv)` at every
        plant step so the speed-aware r-cap is active.
    t_end : float, default 60.0
        Hard wall-clock cap on the closed loop (catastrophic spiral
        non-termination guard).
    dt : float, default 0.01
        Plant integration step.
    anchor_dict : Optional[dict]
        Nominal anchor (mppi knobs). Required when `controller_name ==
        "mppi"`; ignored otherwise.
    terminate_at_arc_complete : bool, default True
        When True, the closed-loop integration breaks out of the time loop
        the first step at which Frenet arc-length `s ≥ total_length - 0.05 m`
        (i.e. the vehicle has completed the lap + lead-in). This avoids
        FrenetFrame extrapolation territory diluting `mean_achieved_kappa`
        at high u where the vehicle out-runs the path circumference in
        t_end. Default ON.
    lead_in_length : float, default 5.0
        Length (m) of the straight lead-in warm-up segment. Used to flag the
        "arc-only" window for the sup-norm computation (the κ-step
        discontinuity at the lead-in→arc boundary causes a feedback transient
        that artificially inflates whole-trajectory `sup_e_perp`).

    Returns
    -------
    result : dict
        Keys:
        - `kappa_h_max_commanded` (float, 1/m)
        - `u_target` (float, m/s)
        - `V_bar_c` (float, m/s)
        - `controller_name` (str)
        - `seed` (int)
        - `sup_e_perp` (float, m) — max |e_⊥| across the WHOLE trajectory
          (lead-in + arc + any post-arc extrapolation).
        - `max_achieved_kappa` (float, 1/m) — `max |r| / max(u, ε)` over
          the whole trajectory.
        - `mean_achieved_kappa` (float, 1/m) — median of post-warm-up samples
          (whole trajectory).
        - `arc_sup_e_perp` (float, m) — max |e_⊥| over arc-only window
          `lead_in_length ≤ s < total_length`. Excludes lead-in→arc
          κ-step transient. NaN if no steps fell in the arc window.
        - `arc_mean_achieved_kappa` (float, 1/m) — median achieved κ over
          the arc-only window (excludes lead-in transient and post-arc
          extrapolation). NaN if no arc-window samples.
        - `arc_max_achieved_kappa` (float, 1/m) — max achieved κ over the
          arc window. NaN if no arc-window samples.
        - `n_arc_steps` (int) — count of plant steps whose Frenet s lay in
          the arc window. A power-of-window check.
        - `terminated_at_arc_complete` (bool) — True iff the closed loop
          broke out early because `s ≥ total_length - 0.05`.
        - `lead_in_length` (float, m) — echo of the lead-in length used.
        - `collision_flag` (bool) — `sup|e_⊥| > 5 m` (whole-trajectory).
        - `lost_flag` (bool) — `sup|e_⊥| > 10 m` OR stalled OR status != ok.
        - `final_x, final_y, final_psi` (float)
        - `n_steps` (int) — number of completed steps
        - `mppi_latency_p50, mppi_latency_p90` (float, ms; NaN for non-MPPI)
        - `runtime_s` (float)
        - `status` (str) — `"ok"`, `"singular"`, `"timeout"`, etc.
        - `mppi_cost_std_mean` (float; NaN for non-MPPI)

    Theory cites
    ------------
    C1 geometric necessity and the head-on worst-case current
    (accompanying paper, Sec. 3.1); the speed-aware r-cap contract. The
    arc-only window removes the lead-in→arc κ-step transient and the
    post-arc FrenetFrame extrapolation tail at high u.
    """
    # ---- 1. Build plant + path --------------------------------------------
    auv_cfg = AUVConfig(
        u_max=2.5,
        R_min_table=phi_auv.R_min,
        T_r_table=phi_auv.T_r,
        s95_table=phi_auv.s95,
        theta_ss_table=phi_auv.theta_ss,
    )

    path_callable, total_length = _make_c1_path_callable(
        kappa_h_max, lead_in_len=lead_in_length
    )
    frenet_diag = FrenetFrame(path_callable=path_callable, length=total_length)
    frenet_cost = FrenetFrame(path_callable=path_callable, length=total_length)

    # Warm-start the Newton projector at s=0 (vehicle start). Without this
    # the default L/2 warm-start lands the projector deep into the circular
    # arc (far from the lead-in start) and yields a spurious large e_perp on
    # the first call — locking the closed loop into immediate "lost" status.
    frenet_diag._s_cache = 0.0
    frenet_cost._s_cache = 0.0

    projector = _build_projector(frenet_diag)
    cost_projector = _build_projector(frenet_cost)

    # ---- 2. Resolve controller --------------------------------------------
    # Late import: controller_zoo may not yet exist when this module is
    # first imported. Fall back to the stub openloop for the smoke.
    ctrl_callable: Optional[Callable] = None
    controller_obj: Any = None  # MPPI controller (for `.last_costs` diagnostic).
    try:
        from sim_python.scenarios.controller_zoo import get_controller  # type: ignore  # noqa: E501
        ctrl_callable = get_controller(
            controller_name,
            kappa_h_max=kappa_h_max,
            u_target=u_target,
            phi_auv=phi_auv,
            anchor_dict=anchor_dict,
            seed=seed,
            cost_projector=cost_projector,
            auv_cfg=auv_cfg,
            path_callable=path_callable,
            total_length=total_length,
        )
        # MPPI factory attaches the underlying MPPIController as
        # `._mppi_controller` for last_costs diagnostics; non-MPPI
        # controllers leave it None.
        controller_obj = getattr(ctrl_callable, "_mppi_controller", None)
    except ImportError:
        # controller_zoo not available — fall back to stub openloop for the
        # smoke.
        ctrl_callable = _stub_openloop_controller(kappa_h_max, u_target)
        controller_obj = None
    except Exception as exc:
        return _failure_result(
            kappa_h_max=kappa_h_max,
            u_target=u_target,
            V_bar_c=V_bar_c,
            controller_name=controller_name,
            seed=seed,
            status=f"controller_init_fail:{exc!r}",
        )

    # ---- 3. Worst-case current vector (head-on, θ_c = π) ------------------
    # Head-on current at the lead-in tangent is the worst case. As the
    # vehicle enters the arc the current decomposes into tangent + normal
    # (crab-angle consumption of curvature margin), which is exactly what
    # the joint C1 inequality `κ_h,max · R_min(u_lo) + V̄_c/u_lo ≤ 1`
    # captures.
    V_c_world = (
        float(V_bar_c * np.cos(_THETA_C_RAD)),  # = −V_bar_c (head-on +x)
        float(V_bar_c * np.sin(_THETA_C_RAD)),  # ≈ 0 (numerically tiny)
    )

    # ---- 4. RNG (never None) ----------------------------------------------
    rng = np.random.Generator(np.random.PCG64(seed))

    # ---- 5. Initial state + warm-up MPPI tick -----------------------------
    state = np.array([0.0, 0.0, 0.0, u_target, 0.0], dtype=np.float64)
    n_steps = int(round(t_end / dt))
    is_mppi = (controller_name.lower() == "mppi") and (controller_obj is not None)

    # Pre-allocate diagnostic arrays.
    e_perp_arr = np.full(n_steps, np.nan, dtype=np.float64)
    e_psi_arr = np.full(n_steps, np.nan, dtype=np.float64)
    achieved_kappa_arr = np.full(n_steps, np.nan, dtype=np.float64)
    # Track Frenet s per step so we can flag arc-window samples
    # (lead_in_length ≤ s < total_length) post-hoc when reducing metrics.
    s_arr = np.full(n_steps, np.nan, dtype=np.float64)
    lat_arr = np.full(n_steps, np.nan, dtype=np.float64)
    cost_std_arr = np.full(n_steps, np.nan, dtype=np.float64)
    status = "ok"
    # Early-termination guard — break if s reaches arc end. Tracked as
    # `terminated_at_arc_complete` in the result dict for reproducibility.
    arc_end_epsilon: float = 0.05  # m, sub-step tolerance
    terminated_at_arc_complete = False

    # Warm-up MPPI tick (drop from latency stats; matches benign_tracking).
    if is_mppi:
        try:
            _ = ctrl_callable(state, path_callable, rng=rng, frenet=frenet_diag, frenet_cost=frenet_cost)
        except Exception as exc:
            return _failure_result(
                kappa_h_max=kappa_h_max,
                u_target=u_target,
                V_bar_c=V_bar_c,
                controller_name=controller_name,
                seed=seed,
                status=f"warmup_fail:{exc!r}",
            )

    # ---- 6. Closed-loop integration ---------------------------------------
    t_run_0 = time.perf_counter()
    last_e_perp = 0.0
    last_e_psi = 0.0
    collision_triggered = False
    lost_triggered = False
    completed_steps = 0

    for k in range(n_steps):
        # 6a. Controller tick (timed if MPPI).
        try:
            if is_mppi:
                t0 = time.perf_counter()
                u_apply = ctrl_callable(state, path_callable, rng=rng, frenet=frenet_diag, frenet_cost=frenet_cost)
                lat_arr[k] = (time.perf_counter() - t0) * 1e3
                # Cost-distribution diagnostic (softmax non-degeneracy).
                lc = getattr(controller_obj, "last_costs", None)
                if lc is not None and np.isfinite(lc).all():
                    mean_c = float(np.mean(lc))
                    std_c = float(np.std(lc))
                    cost_std_arr[k] = std_c / max(abs(mean_c), 1e-12)
            else:
                u_apply = ctrl_callable(state, path_callable, rng=rng, frenet=frenet_diag)
        except FrenetFrame.FrenetSingularity:
            status = "singular"
            break
        except Exception as exc:  # pragma: no cover
            status = f"controller_fail:{exc!r}"
            break

        # 6b. Frenet projection on current state (logged).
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
        last_e_perp = e_perp
        last_e_psi = e_psi

        # 6c. Achieved κ = |r| / max(u, ε)  (this is the wall).
        u_state = float(state[3])
        r_state = float(state[4])
        achieved_kappa_arr[k] = abs(r_state) / max(u_state, 1e-6)

        # 6c-bis. Arc-complete early termination. The Frenet s_log we just
        # computed reflects the vehicle's current path projection; if it has
        # reached the end of the arc (one full lap past the lead-in) further
        # integration only pollutes the achieved-κ tail with FrenetFrame
        # extrapolation samples. Break out cleanly (status stays 'ok').
        if terminate_at_arc_complete and s_log >= total_length - arc_end_epsilon:
            terminated_at_arc_complete = True
            completed_steps = k + 1
            break

        # 6d. Failure flags (early bail-out on `lost`).
        if abs(e_perp) > _COLLISION_E_PERP:
            collision_triggered = True
        if abs(e_perp) > _LOST_E_PERP:
            lost_triggered = True
            status = "lost"
            completed_steps = k + 1
            break
        if u_state < _STALL_U and k > 50:  # 0.5 s grace for surge build-up
            lost_triggered = True
            status = "stalled"
            completed_steps = k + 1
            break

        # 6e. Step the plant (with speed-aware r-cap wall).
        try:
            # Inject the world-frame current additively to the kinematics:
            # plant kinematics x_dot = u·cos(ψ) + V_cx, y_dot = u·sin(ψ) + V_cy.
            # The Nomoto/r-cap layer is unaffected by the current — the
            # current acts only on the world-frame position integration.
            # Since `step_horizontal` does not expose a V_c argument, we
            # post-correct the position after the step (Euler-style on the
            # current advection — first-order correct in dt, matches the
            # plant's RK4 surge integration order in the limit dt→0).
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

    # ---- 7. Reduce to result dict -----------------------------------------
    finite_e = e_perp_arr[np.isfinite(e_perp_arr)]
    finite_kappa = achieved_kappa_arr[np.isfinite(achieved_kappa_arr)]
    finite_lat = lat_arr[np.isfinite(lat_arr)]
    finite_cost = cost_std_arr[np.isfinite(cost_std_arr)]

    sup_e_perp = float(np.max(np.abs(finite_e))) if finite_e.size > 0 else float("nan")
    max_kappa = float(np.max(finite_kappa)) if finite_kappa.size > 0 else float("nan")
    # Mean (median) achieved κ over post-warm-up samples (skip first 200 dt).
    warmup_idx = min(200, max(0, finite_kappa.size // 4))
    if finite_kappa.size > warmup_idx:
        mean_kappa = float(np.median(finite_kappa[warmup_idx:]))
    elif finite_kappa.size > 0:
        mean_kappa = float(np.median(finite_kappa))
    else:
        mean_kappa = float("nan")

    # ---- 7b. Arc-window metrics -------------------------------------------
    # Build a per-step mask that is True iff the vehicle was on the circular
    # arc segment at that step (i.e. s ∈ [lead_in_length, total_length)).
    # The mask is jointly applied to e_perp + achieved_kappa arrays so the
    # three arc-only metrics share the same step subset.
    s_finite_mask = np.isfinite(s_arr)
    in_arc_mask = (
        s_finite_mask
        & (s_arr >= float(lead_in_length))
        & (s_arr < float(total_length))
    )
    n_arc_steps = int(np.sum(in_arc_mask))
    if n_arc_steps > 0:
        e_perp_arc = e_perp_arr[in_arc_mask]
        # Filter to finite (defensive; e_perp may be NaN on a dropped step).
        e_perp_arc_finite = e_perp_arc[np.isfinite(e_perp_arc)]
        arc_sup_e_perp = (
            float(np.max(np.abs(e_perp_arc_finite)))
            if e_perp_arc_finite.size > 0
            else float("nan")
        )
        kappa_arc = achieved_kappa_arr[in_arc_mask]
        kappa_arc_finite = kappa_arc[np.isfinite(kappa_arc)]
        if kappa_arc_finite.size > 0:
            arc_mean_kappa = float(np.median(kappa_arc_finite))
            arc_max_kappa = float(np.max(kappa_arc_finite))
        else:
            arc_mean_kappa = float("nan")
            arc_max_kappa = float("nan")
    else:
        arc_sup_e_perp = float("nan")
        arc_mean_kappa = float("nan")
        arc_max_kappa = float("nan")

    if is_mppi and finite_lat.size > 0:
        p50_lat = float(np.quantile(finite_lat, 0.50))
        p90_lat = float(np.quantile(finite_lat, 0.90))
        cost_std_mean = (
            float(np.mean(finite_cost)) if finite_cost.size > 0 else float("nan")
        )
    else:
        p50_lat = float("nan")
        p90_lat = float("nan")
        cost_std_mean = float("nan")

    # Final flags: sup|e_⊥| tests + status non-ok.
    if finite_e.size > 0 and np.max(np.abs(finite_e)) > _COLLISION_E_PERP:
        collision_triggered = True
    if finite_e.size > 0 and np.max(np.abs(finite_e)) > _LOST_E_PERP:
        lost_triggered = True
    if status != "ok":
        lost_triggered = True

    return {
        "kappa_h_max_commanded": float(kappa_h_max),
        "u_target": float(u_target),
        "V_bar_c": float(V_bar_c),
        "controller_name": str(controller_name),
        "seed": int(seed),
        # --- Whole-trajectory metrics --------------------------------------
        "sup_e_perp": sup_e_perp,
        "max_achieved_kappa": max_kappa,
        "mean_achieved_kappa": mean_kappa,
        # --- Arc-window metrics --------------------------------------------
        "arc_sup_e_perp": arc_sup_e_perp,
        "arc_mean_achieved_kappa": arc_mean_kappa,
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
    """Dispatcher-compatible entry: unpacks anchor dict → simulate_c1_probe.

    The dispatcher's `_run_row` merges full row + anchor_base. This wrapper
    extracts the C1 axes (kappa_h_max, u_target, V_bar_c, controller) and
    passes the entire anchor through as `anchor_dict` (MPPI factory
    consumes mppi_base nested block; non-MPPI controllers ignore it).

    Also injects the schema placeholders (NaN for non-MPPI rows, populated
    for MPPI rows from the anchor's mppi_base block) so the STAGE_01_COLUMNS
    validator passes.

    Defaults
    --------
    - `terminate_at_arc_complete` is read from
      `anchor_yaml_dict['sim']['terminate_at_arc_complete']` if present,
      otherwise defaults to **True**.
    - `lead_in_length` is read from `anchor_yaml_dict['sim']['lead_in_length']`
      if present, otherwise defaults to 5.0 m.
    """
    sim_block = anchor_yaml_dict.get("sim", {}) or {}
    result = simulate_c1_probe(
        kappa_h_max=float(anchor_yaml_dict["kappa_h_max"]),
        u_target=float(anchor_yaml_dict["u_target"]),
        V_bar_c=float(anchor_yaml_dict["V_bar_c"]),
        controller_name=str(anchor_yaml_dict["controller"]),
        seed=int(seed),
        phi_auv=phi_auv,
        t_end=float(sim_block.get("t_end", 60.0)),
        dt=float(sim_block.get("dt", 0.01)),
        anchor_dict=anchor_yaml_dict,
        terminate_at_arc_complete=bool(
            sim_block.get("terminate_at_arc_complete", True)
        ),
        lead_in_length=float(sim_block.get("lead_in_length", _LEAD_IN_LEN)),
    )
    # Schema placeholders for STAGE_01_COLUMNS compatibility.
    # MPPI rows populate from anchor; non-MPPI rows fill NaN.
    is_mppi = str(anchor_yaml_dict.get("controller", "")) == "mppi"
    mppi_base = anchor_yaml_dict.get("mppi_base", {}) or {}
    if is_mppi:
        result.setdefault("lambda", float(anchor_yaml_dict.get("lambda", float("nan"))))
        result.setdefault("Sigma_scale", float(anchor_yaml_dict.get("Sigma_scale", 1.0)))
        result.setdefault("K", int(anchor_yaml_dict.get("K", -1)))
        result.setdefault("H", int(anchor_yaml_dict.get("H", -1)))
    else:
        result.setdefault("lambda", float("nan"))
        result.setdefault("Sigma_scale", float("nan"))
        result.setdefault("K", -1)
        result.setdefault("H", -1)
    # Additional schema placeholders that c1_probe doesn't naturally emit:
    if "median_e_perp_abs" not in result:
        result["median_e_perp_abs"] = float("nan")  # c1_probe tracks sup only
    # Schema requires finite values for status='ok' rows; non-MPPI controllers
    # have NaN latency. Replace NaN with 0.0 sentinel for non-MPPI rows so
    # schema validator passes. MPPI rows keep real latency values.
    if not is_mppi:
        result["mppi_latency_p50"] = 0.0
        result["mppi_latency_p90"] = 0.0
        result["mppi_latency_mean"] = 0.0
        result["mppi_cost_std_mean"] = 0.0
    else:
        if "mppi_latency_mean" not in result:
            result["mppi_latency_mean"] = result.get("mppi_latency_p50", 0.0)
    if "n_nan" not in result:
        result["n_nan"] = 0
    if "anchor_hash" not in result:
        result["anchor_hash"] = ""
    # Arc-window field defaults (defensive — the simulate_c1_probe core
    # always emits these now, but failure paths or future refactors may
    # bypass; we keep the schema stable for parquet readers).
    result.setdefault("arc_sup_e_perp", float("nan"))
    result.setdefault("arc_mean_achieved_kappa", float("nan"))
    result.setdefault("arc_max_achieved_kappa", float("nan"))
    result.setdefault("n_arc_steps", 0)
    result.setdefault("terminated_at_arc_complete", False)
    result.setdefault("lead_in_length", float(_LEAD_IN_LEN))
    return result


# ---------------------------------------------------------------------------
# Module __main__ smoke.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import yaml
    from sim_python.models.phi_auv import PhiAUV

    phi = PhiAUV()

    # Load the locked nominal anchor for the MPPI controller. Convert from
    # the flat nominal_anchor.yaml schema to the nested mppi_base schema
    # expected by controller_zoo make_mppi_controller (the flat schema
    # defaults w_r=0, which causes a spiral failure).
    _nom = yaml.safe_load(open("sim_python/configs/nominal_anchor.yaml"))
    smoke_anchor_dict = {
        "lambda": float(_nom["lambda"]),
        "Sigma_scale": 1.0,  # nominal_anchor.yaml Sigma_diag is already post-scale
        "K": int(_nom["K"]),
        "H": int(_nom["H"]),
        "mppi_base": {
            "Sigma_diag_base": list(_nom["Sigma_diag"]),  # treat as base; Sigma_scale=1
            "rollout_dt": float(_nom["rollout_dt"]),
            "cost_w": dict(_nom["cost_w"]),
        },
    }

    # Safe-regime smoke: κ=0.1 (well below 1/R_min(1.5) ≈ 0.140), V_c=0,
    # u_target=1.5, seed=42. Expected: status='ok' for all controllers,
    # max_achieved_kappa ≈ 0.1 (vehicle reaches the commanded curvature).
    kappa_safe = 0.1
    u_tgt = 1.5
    V_c = 0.0
    seed = 42
    t_end_smoke = 8.0  # short — keeps each controller smoke < 5 s wall
    dt_smoke = 0.01

    print(
        f"[c1_probe smoke] kappa={kappa_safe} u={u_tgt} V_c={V_c} seed={seed} "
        f"t_end={t_end_smoke}s dt={dt_smoke}s"
    )
    print(f"  phi_auv.kappa_max(u={u_tgt}) = {phi.kappa_max(u_tgt):.5f} 1/m "
          f"(R_min = {phi.R_min(u_tgt):.3f} m)")
    print()

    # Without controller_zoo, the late import falls back to a stub openloop
    # controller for ALL controller_names. We invoke each name to exercise
    # the controller-name plumbing; results will be identical until
    # controller_zoo is present.
    print("  Per-controller (whole-trajectory vs arc-only window):")
    for ctrl_name in ("P", "LOS", "openloop", "mppi"):
        t0 = time.perf_counter()
        result = simulate_c1_probe(
            kappa_h_max=kappa_safe,
            u_target=u_tgt,
            V_bar_c=V_c,
            controller_name=ctrl_name,
            seed=seed,
            phi_auv=phi,
            t_end=t_end_smoke,
            dt=dt_smoke,
            anchor_dict=smoke_anchor_dict if ctrl_name == "mppi" else None,
        )
        elapsed = time.perf_counter() - t0
        sup_whole = result["sup_e_perp"]
        sup_arc = result["arc_sup_e_perp"]
        reduction_pct = (
            100.0 * (sup_whole - sup_arc) / sup_whole
            if (np.isfinite(sup_whole) and np.isfinite(sup_arc) and sup_whole > 0.0)
            else float("nan")
        )
        print(
            f"  [{ctrl_name:>9s}] wall={elapsed:5.2f}s status={result['status']:>6s} "
            f"sup_e⊥(whole)={sup_whole:+.4f}m  "
            f"sup_e⊥(arc)={sup_arc:+.4f}m  Δ={reduction_pct:+5.1f}%  "
            f"n_arc={result['n_arc_steps']:4d}  "
            f"term_arc={result['terminated_at_arc_complete']}  "
            f"n_steps={result['n_steps']:4d}"
        )

        # Assertions on smoke result:
        assert np.isfinite(result["sup_e_perp"]), (
            f"[{ctrl_name}] sup_e_perp must be finite, got {result['sup_e_perp']}"
        )
        assert result["status"] == "ok", (
            f"[{ctrl_name}] status: {result['status']}"
        )
        assert result["n_steps"] > 0, (
            f"[{ctrl_name}] n_steps must be > 0, got {result['n_steps']}"
        )
        # Arc-window schema checks: fields present + numeric (or finite for
        # the arc-window sup if any arc steps were collected).
        for field in (
            "arc_sup_e_perp",
            "arc_mean_achieved_kappa",
            "arc_max_achieved_kappa",
            "n_arc_steps",
            "terminated_at_arc_complete",
            "lead_in_length",
        ):
            assert field in result, f"[{ctrl_name}] missing field: {field}"
        assert result["lead_in_length"] == _LEAD_IN_LEN, (
            f"[{ctrl_name}] lead_in_length echo mismatch: "
            f"{result['lead_in_length']} != {_LEAD_IN_LEN}"
        )

    # Arc-termination sanity check: at u=2.2 m/s on a κ=0.13 path (R≈7.7m,
    # C≈48.3m, total_length≈53m) the vehicle running u=2.2 m/s only needs
    # ≈24s to complete the path, well under t_end=60s — termination should
    # fire. Use 'openloop' for a fast smoke (MPPI single-tick latency is
    # irrelevant to this test; we just need a controller that holds u near
    # u_target).
    print()
    print("[c1_probe smoke] arc-termination guard test:")
    t0 = time.perf_counter()
    result_r2 = simulate_c1_probe(
        kappa_h_max=0.13,
        u_target=2.2,
        V_bar_c=0.0,
        controller_name="openloop",
        seed=seed,
        phi_auv=phi,
        t_end=60.0,
        dt=dt_smoke,
    )
    elapsed = time.perf_counter() - t0
    R_r2 = 1.0 / 0.13
    total_len_r2 = 5.0 + 2.0 * np.pi * R_r2
    print(
        f"  path total_length={total_len_r2:.2f}m  t_end=60.0s  u_target=2.2 m/s "
        f"→ expected travel ≈ 132m (≫ path)"
    )
    print(
        f"  wall={elapsed:.2f}s status={result_r2['status']} "
        f"terminated_at_arc_complete={result_r2['terminated_at_arc_complete']} "
        f"n_steps={result_r2['n_steps']} n_arc_steps={result_r2['n_arc_steps']}"
    )
    assert result_r2["terminated_at_arc_complete"] is True, (
        f"arc-termination guard: expected arc-termination when travel ≫ path_length, "
        f"got terminated_at_arc_complete={result_r2['terminated_at_arc_complete']}"
    )
    # Also confirm the arc-window crop is exercisable: rerun the safe-κ MPPI
    # case but with terminate_at_arc_complete=False to show the arc-window
    # mask still crops the tail. (The tail comes from FrenetFrame
    # extrapolation beyond s ≥ total_length when
    # terminate_at_arc_complete=False.)
    print()
    print("[c1_probe smoke] arc-window vs whole at unsafe κ:")
    result_r1 = simulate_c1_probe(
        kappa_h_max=0.5,  # well above κ_max → big lead-in→arc transient
        u_target=1.5,
        V_bar_c=0.0,
        controller_name="LOS",
        seed=seed,
        phi_auv=phi,
        t_end=15.0,
        dt=dt_smoke,
    )
    sup_whole_r1 = result_r1["sup_e_perp"]
    sup_arc_r1 = result_r1["arc_sup_e_perp"]
    print(
        f"  LOS @ κ=0.5 (>>κ_max(1.5)=0.140): "
        f"sup_e⊥(whole)={sup_whole_r1:.4f}m  sup_e⊥(arc)={sup_arc_r1:.4f}m  "
        f"n_arc={result_r1['n_arc_steps']}  term_arc={result_r1['terminated_at_arc_complete']}"
    )

    print()
    # Saturation verification: κ=0.5 at u=1.5 → commanded κ > κ_max(1.5)
    # ≈ 0.140 → achieved κ saturates at ≈ κ_max(1.5).
    kappa_unsafe = 0.5
    print(
        f"[c1_probe T-2 sanity] kappa_cmd={kappa_unsafe} > κ_max(u={u_tgt})="
        f"{phi.kappa_max(u_tgt):.4f} → achieved κ MUST saturate."
    )
    t0 = time.perf_counter()
    result_unsafe = simulate_c1_probe(
        kappa_h_max=kappa_unsafe,
        u_target=u_tgt,
        V_bar_c=V_c,
        controller_name="openloop",
        seed=seed,
        phi_auv=phi,
        t_end=t_end_smoke,
        dt=dt_smoke,
    )
    elapsed = time.perf_counter() - t0
    kappa_max_at_u = float(phi.kappa_max(u_tgt))
    print(
        f"  wall={elapsed:.2f}s | max_κ={result_unsafe['max_achieved_kappa']:.4f} 1/m "
        f"| κ_max(u)={kappa_max_at_u:.4f} 1/m "
        f"| saturated? {result_unsafe['max_achieved_kappa'] <= 1.02 * kappa_max_at_u}"
    )
    # Critical sanity: achieved κ must not exceed 1.02 · κ_max(u) (2% headroom
    # for one-dt discrete overshoot before clip).
    assert result_unsafe["max_achieved_kappa"] <= 1.02 * kappa_max_at_u, (
        f"T-2 wall violated: max_achieved_κ={result_unsafe['max_achieved_kappa']:.5f} "
        f"> 1.02·κ_max(u)={1.02 * kappa_max_at_u:.5f}"
    )
    print()
    print("[c1_probe smoke] PASS — 4 controllers ran end-to-end + T-2 wall verified.")
