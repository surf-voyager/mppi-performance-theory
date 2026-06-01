"""C2 non-accumulation probe (sequential curvature onsets).

The vehicle is asked to track a path consisting of a short straight
lead-in (κ=0) followed by ``n_onsets`` sequential circular arc segments
each of arc-length ``Δs = Δs_factor · s95(u_target)``. Per onset i the
signed curvature is

    κ_i = sign_i · kappa_per_onset
    sign_i = +1                          if homochiral=True (same-handed)
    sign_i = (+1, -1, +1, -1, ...)[i]   if homochiral=False (alternating)

Non-accumulation hypothesis (accompanying paper, Sec. 3.5):

    Δs ≳ s95(u)   ⇒   per-onset transient damps before the next κ-step
                       ⇒   sup_e_⊥ across n_onsets stays bounded
                       (Spearman ρ(n_onsets, sup_e_⊥) < 0.3)

    Δs ≪ s95(u) AND homochiral=True   ⇒   transients overlap with same-sign
                                          residual; amplitude accumulates
                                          (Spearman ρ > 0.5; ratio
                                          sup_e_⊥(n=10)/sup_e_⊥(n=1) > 2)

The same-handed (homochiral) case is the natural failure case (accompanying
paper, Sec. 3.5): each onset's residual error has the same sign, so
amplitude superposes linearly. The alternating case is the control:
residuals cancel.

This scenario is **MPPI-only** (nominal anchor from
``sim_python/configs/nominal_anchor.yaml``). The C2 ISS sufficiency result
(accompanying paper, Sec. 3.2; Khalil 4.19 p.176) is anchored on the LOS-
equivalent autopilot used by MPPI.

Arc-only windowing pattern inherited from c1_probe: ``arc_*`` fields
exclude the lead-in→arc κ-step transient at s=lead_in_len.

Theory cites
------------
- Non-accumulation gate Δs_min ≳ s95 (accompanying paper, Sec. 3.5).
- Homochiral-spiral amplitude accumulation (Sec. 3.5).
- The arc-only windowing pattern shared with c1_probe.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from sim_python.models.auv_3d_decoupled import AUVConfig, step_horizontal
from sim_python.models.frenet import FrenetFrame


# ---------------------------------------------------------------------------
# Constants (inherited from c1_probe).
# ---------------------------------------------------------------------------

_LEAD_IN_LEN: float = 5.0           # m, straight warm-up (matches c1_probe)
_COLLISION_E_PERP: float = 5.0      # m, |e_⊥| > → collision_flag
_LOST_E_PERP: float = 10.0          # m, |e_⊥| > → lost_flag
_STALL_U: float = 0.1               # m/s, surge stall threshold
_THETA_C_RAD: float = np.pi         # head-on worst-case current direction
                                    # (this test is plant-level — V_c=0 by default)
_ARC_END_EPSILON: float = 0.05      # m, sub-step tolerance for arc-complete


# ---------------------------------------------------------------------------
# Path geometry: lead-in + n_onsets sequential arc segments.
# ---------------------------------------------------------------------------


def _make_c2_non_accumulation_path(
    Delta_s: float,
    n_onsets: int,
    kappa_per_onset: float,
    homochiral: bool,
    lead_in_len: float = _LEAD_IN_LEN,
) -> Tuple[Callable[[float], Tuple[float, float, float, float]], float, List[float], List[Tuple[float, float, float]]]:
    """Build a ``path(s) → (x, y, ψ_tangent, κ_signed)`` for the probe.

    Geometry: straight lead-in of length ``lead_in_len`` along +x; then a
    sequence of ``n_onsets`` circular-arc segments each of arc-length
    ``Δs``. Segment i has signed curvature

        κ_i = sign_i · kappa_per_onset
        sign_i = +1                          if homochiral=True
        sign_i = (+1, -1, +1, -1, ...)[i]   if homochiral=False

    The total path length = ``lead_in_len + n_onsets · Δs``.

    To avoid integrating circular arcs at every path query we precompute
    each segment's (x_start, y_start, ψ_start) at arc-length
    ``s = lead_in_len + i · Δs``, then resolve a query ``s`` to its
    segment and advance along the arc analytically.

    Parameters
    ----------
    Delta_s : float
        Arc-length per onset segment (= Δs_factor · s95(u_target)).
    n_onsets : int
        Number of sequential curvature segments (positive int).
    kappa_per_onset : float
        Magnitude of signed curvature per segment (1/m, positive).
    homochiral : bool
        True → all segments same sign (+1); False → alternating ±1.
    lead_in_len : float, default 5.0
        Straight lead-in length [m].

    Returns
    -------
    path_callable : Callable
        ``s ↦ (x, y, ψ_t, κ_signed)`` over ``s ∈ [0, total_length]``.
    total_length : float
        Total arc length = ``lead_in_len + n_onsets · Δs``.
    onset_s_starts : list of float
        Arc-length of each onset start (length ``n_onsets``); useful for
        per-onset window masking (post-loop reducer).
    seg_starts : list of (x, y, ψ)
        Position + tangent angle at each segment start. Internal, returned
        for diagnostics / tests; the path callable closes over it.

    Theory cite
    -----------
    Δs ≳ s95 non-accumulation gate (accompanying paper, Sec. 3.5).
    """
    if n_onsets < 1:
        raise ValueError(f"n_onsets must be ≥ 1, got {n_onsets}")
    if Delta_s <= 0.0:
        raise ValueError(f"Delta_s must be > 0, got {Delta_s}")
    if kappa_per_onset <= 0.0:
        raise ValueError(f"kappa_per_onset must be > 0, got {kappa_per_onset}")

    # Signed curvature per segment.
    signs: List[float] = []
    for i in range(n_onsets):
        if homochiral:
            signs.append(+1.0)
        else:
            signs.append(+1.0 if (i % 2 == 0) else -1.0)
    kappas_signed: List[float] = [s * kappa_per_onset for s in signs]

    # Precompute segment start points. The lead-in ends at (lead_in_len, 0)
    # with tangent ψ=0. Each arc segment advances tangent angle by
    # κ_signed · Δs and position by the corresponding circle chord.
    seg_starts: List[Tuple[float, float, float]] = []
    onset_s_starts: List[float] = []
    x_cur = float(lead_in_len)
    y_cur = 0.0
    psi_cur = 0.0
    for i in range(n_onsets):
        seg_starts.append((x_cur, y_cur, psi_cur))
        onset_s_starts.append(float(lead_in_len + i * Delta_s))
        # Advance through the i-th arc of length Δs at signed curvature.
        k_i = kappas_signed[i]
        # End-of-segment tangent angle:
        psi_end = psi_cur + k_i * Delta_s
        # Position at end of segment: circle of radius R = 1/|k_i| centred
        # perpendicular-left of the tangent at the segment start (for k_i>0).
        # We integrate the unit-tangent (cos ψ, sin ψ) along the arc:
        #   x_end = x_cur + ∫_0^{Δs} cos(ψ_cur + k_i · σ) dσ
        #          = x_cur + (sin(ψ_end) − sin(ψ_cur)) / k_i
        #   y_end = y_cur + ∫_0^{Δs} sin(ψ_cur + k_i · σ) dσ
        #          = y_cur + (−cos(ψ_end) + cos(ψ_cur)) / k_i
        # (For straight segments k_i=0 we never reach this branch by
        # construction — kappa_per_onset > 0 guard above.)
        x_end = x_cur + (np.sin(psi_end) - np.sin(psi_cur)) / k_i
        y_end = y_cur + (-np.cos(psi_end) + np.cos(psi_cur)) / k_i
        x_cur, y_cur, psi_cur = float(x_end), float(y_end), float(psi_end)

    total_length = float(lead_in_len + n_onsets * Delta_s)

    # Closure-capture the precomputed segment starts + signed κs for path().
    seg_starts_arr = np.asarray(seg_starts, dtype=np.float64)        # (n,3)
    kappas_signed_arr = np.asarray(kappas_signed, dtype=np.float64)  # (n,)
    _lead_in = float(lead_in_len)
    _Delta_s = float(Delta_s)
    _n = int(n_onsets)

    def path(s: float) -> Tuple[float, float, float, float]:
        """Path query: ``s ∈ [0, total_length]`` → ``(x, y, ψ_t, κ_signed)``."""
        s_q = float(s)
        if s_q <= _lead_in:
            # Straight lead-in along +x, ψ=0, κ=0.
            return (s_q, 0.0, 0.0, 0.0)
        # Locate segment index (clamp to last segment for s ≥ total).
        arc_s = s_q - _lead_in
        seg_idx = int(arc_s // _Delta_s)
        if seg_idx >= _n:
            seg_idx = _n - 1
        s_local = arc_s - seg_idx * _Delta_s  # local arc-length within seg
        x0, y0, psi0 = (
            float(seg_starts_arr[seg_idx, 0]),
            float(seg_starts_arr[seg_idx, 1]),
            float(seg_starts_arr[seg_idx, 2]),
        )
        k = float(kappas_signed_arr[seg_idx])
        # Tangent angle at local arc-length s_local within segment:
        psi_t = psi0 + k * s_local
        # Position: same chord integral as in the precomputation.
        x_pt = x0 + (np.sin(psi_t) - np.sin(psi0)) / k
        y_pt = y0 + (-np.cos(psi_t) + np.cos(psi0)) / k
        return (float(x_pt), float(y_pt), float(psi_t), float(k))

    return path, total_length, onset_s_starts, seg_starts


# ---------------------------------------------------------------------------
# Frenet projector closure (matches c1_probe pattern).
# ---------------------------------------------------------------------------


def _build_projector(
    frenet: FrenetFrame,
) -> Callable[[np.ndarray], Tuple[float, float, float]]:
    """Return a stateless projector closure backed by ``frenet.project``."""

    def project(state: np.ndarray) -> Tuple[float, float, float]:
        x = float(state[0])
        y = float(state[1])
        psi = float(state[2]) if state.shape[0] > 2 else 0.0
        s, e_perp, e_psi = frenet.project((x, y, psi))
        return float(s), float(e_perp), float(e_psi)

    return project


# ---------------------------------------------------------------------------
# Failure result builder (uniform-shape dict for early bail-out paths).
# ---------------------------------------------------------------------------


def _failure_result(
    *,
    Delta_s_factor: float,
    n_onsets: int,
    u_target: float,
    kappa_per_onset: float,
    homochiral: bool,
    V_bar_c: float,
    seed: int,
    status: str,
    s95_at_u: float,
    Delta_s_target: float,
) -> Dict[str, Any]:
    """Build a uniform-shape failure dict (mirrors c1_probe._failure_result).

    The schema MUST stay uniform between OK and failure rows so the parquet
    validator passes.
    """
    return {
        "Delta_s_factor": float(Delta_s_factor),
        "n_onsets": int(n_onsets),
        "u_target": float(u_target),
        "kappa_per_onset": float(kappa_per_onset),
        "homochiral": bool(homochiral),
        "V_bar_c": float(V_bar_c),
        "seed": int(seed),
        "Delta_s_target": float(Delta_s_target),
        "s95_at_u": float(s95_at_u),
        "sup_e_perp": float("nan"),
        "arc_sup_e_perp": float("nan"),
        "sup_e_perp_per_onset_mean": float("nan"),
        "sup_e_perp_per_onset_max": float("nan"),
        "max_e_perp_at_onset": [],
        "mean_achieved_kappa": float("nan"),
        "arc_mean_achieved_kappa": float("nan"),
        "max_achieved_kappa": float("nan"),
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


def simulate_non_accumulation(
    Delta_s_factor: float,
    n_onsets: int,
    u_target: float,
    kappa_per_onset: float,
    homochiral: bool,
    seed: int,
    phi_auv: Any,
    anchor_dict: Dict[str, Any],
    V_bar_c: float = 0.0,
    t_end: float = 90.0,
    dt: float = 0.01,
    terminate_at_arc_complete: bool = True,
    lead_in_length: float = _LEAD_IN_LEN,
) -> Dict[str, Any]:
    """Non-accumulation probe — sequential curvature steps with spacing Δs.

    By the non-accumulation result (accompanying paper, Sec. 3.5):

        Non-accumulation holds if Δs ≥ s95(u): each onset's transient
        damps before the next κ-step. If Δs < s95, transients overlap
        → sup_e_⊥ grows with n_onsets (in the homochiral case).

    The path consists of a 5 m straight lead-in (κ=0) followed by
    ``n_onsets`` sequential circular arc segments each of arc-length

        Δs = Δs_factor · s95(u_target)         [m]

    with signed curvature ±``kappa_per_onset`` per segment (sign per
    ``homochiral`` toggle).

    Parameters
    ----------
    Delta_s_factor : float
        Spacing of κ-onsets, in multiples of s95(u_target). Critical
        thresholds: <1 = unsafe (transients overlap), ≥1 = safe.
    n_onsets : int
        Number of sequential κ-segments (≥ 1).
    u_target : float
        Surge setpoint [m/s]. s95(u_target) is read from phi_auv.
    kappa_per_onset : float
        Magnitude of signed κ per segment [1/m]. Fixed at 0.05 (well below
        the C1 feasibility wall, half-margin headroom).
    homochiral : bool
        True → all segments same sign (worst case for amplitude
        accumulation); False → alternating ±1 (control: residuals cancel).
    seed : int
        Per-row seed → ``np.random.Generator(np.random.PCG64(seed))``.
    phi_auv : PhiAUV
        Φ_AUV instance; provides ``s95(u_target)``, ``T_r(u_target)``,
        and the speed-aware r-cap inside ``step_horizontal``.
    anchor_dict : dict
        MPPI nominal anchor (read by ``controller_zoo.make_mppi_controller``).
        Required — this scenario is MPPI-only.
    V_bar_c : float, default 0.0
        Constant current magnitude. This is a plant-level test (not a C1
        test); default is no-current. The sweep does not vary V_bar_c.
    t_end : float, default 90.0
        Hard wall-clock cap [s].
    dt : float, default 0.01
        Plant integration step [s].
    terminate_at_arc_complete : bool, default True
        Break out of the loop the first step at which ``s ≥ total_length −
        0.05 m``. Default ON.
    lead_in_length : float, default 5.0
        Straight lead-in length [m] (matches c1_probe).

    Returns
    -------
    result : dict
        Schema (with the arc-window fields shared with c1_probe):

        Axis echos:
          - ``Delta_s_factor`` (float), ``n_onsets`` (int)
          - ``u_target`` (float), ``kappa_per_onset`` (float)
          - ``homochiral`` (bool), ``V_bar_c`` (float), ``seed`` (int)

        Derived path parameters:
          - ``Delta_s_target`` (float, m): ``Δs_factor · s95(u_target)``
          - ``s95_at_u`` (float, m): ``phi_auv.s95(u_target)`` lookup

        Whole-trajectory metrics (lead-in + arcs + tail):
          - ``sup_e_perp`` (float, m): max |e_⊥| across entire trajectory.
          - ``max_achieved_kappa`` (float, 1/m), ``mean_achieved_kappa`` (1/m).

        Arc-only window metrics (excludes lead-in→arc transient):
          - ``arc_sup_e_perp`` (float, m)
          - ``arc_max_achieved_kappa`` (float, 1/m)
          - ``arc_mean_achieved_kappa`` (float, 1/m)
          - ``n_arc_steps`` (int)
          - ``terminated_at_arc_complete`` (bool)
          - ``lead_in_length`` (float)

        Per-onset metrics (core non-accumulation diagnostic):
          - ``max_e_perp_at_onset`` (list of float, length ``n_onsets``):
            max |e_⊥| in the [s_onset, s_onset + Δs) window of each onset.
            NaN entries where no plant step lay in that window.
          - ``sup_e_perp_per_onset_mean`` (float, m): mean of finite
            ``max_e_perp_at_onset`` entries.
          - ``sup_e_perp_per_onset_max`` (float, m): max over onsets.

        Meta + flags:
          - ``collision_flag`` (bool), ``lost_flag`` (bool)
          - ``final_x``, ``final_y``, ``final_psi`` (float)
          - ``n_steps`` (int)
          - ``mppi_latency_p50``, ``mppi_latency_p90`` (float, ms)
          - ``runtime_s`` (float)
          - ``status`` (str): ``"ok"``, ``"singular"``, etc.
          - ``mppi_cost_std_mean`` (float)

    Theory cites
    ------------
    Non-accumulation gate and homochiral-spiral amplitude accumulation
    (accompanying paper, Sec. 3.5); the arc-only windowing pattern shared
    with c1_probe.
    """
    # ---- 0. Resolve theory-side parameters ----------------------------------
    s95_at_u = float(phi_auv.s95(u_target))
    Delta_s_target = float(Delta_s_factor) * s95_at_u

    # ---- 1. Build plant + path ---------------------------------------------
    auv_cfg = AUVConfig(
        u_max=2.5,
        R_min_table=phi_auv.R_min,
        T_r_table=phi_auv.T_r,
        s95_table=phi_auv.s95,
        theta_ss_table=phi_auv.theta_ss,
    )

    try:
        path_callable, total_length, onset_s_starts, _seg_starts = (
            _make_c2_non_accumulation_path(
                Delta_s=Delta_s_target,
                n_onsets=int(n_onsets),
                kappa_per_onset=float(kappa_per_onset),
                homochiral=bool(homochiral),
                lead_in_len=float(lead_in_length),
            )
        )
    except ValueError as exc:
        return _failure_result(
            Delta_s_factor=Delta_s_factor,
            n_onsets=n_onsets,
            u_target=u_target,
            kappa_per_onset=kappa_per_onset,
            homochiral=homochiral,
            V_bar_c=V_bar_c,
            seed=seed,
            status=f"path_build_fail:{exc!r}",
            s95_at_u=s95_at_u,
            Delta_s_target=Delta_s_target,
        )

    frenet_diag = FrenetFrame(path_callable=path_callable, length=total_length)
    frenet_cost = FrenetFrame(path_callable=path_callable, length=total_length)
    # Warm-start the Newton projector at s=0 (matches c1_probe).
    frenet_diag._s_cache = 0.0
    frenet_cost._s_cache = 0.0
    projector = _build_projector(frenet_diag)
    cost_projector = _build_projector(frenet_cost)

    # ---- 2. Resolve MPPI controller (MPPI-only scenario) ------------------
    try:
        from sim_python.scenarios.controller_zoo import get_controller  # noqa: E501
        ctrl_callable = get_controller(
            "mppi",
            kappa_h_max=float(kappa_per_onset),  # used for cost scaling
            u_target=float(u_target),
            phi_auv=phi_auv,
            anchor_dict=anchor_dict,
            seed=int(seed),
            cost_projector=cost_projector,
            auv_cfg=auv_cfg,
            path_callable=path_callable,
            total_length=total_length,
            dt=float(dt),
            path_length=float(total_length),
        )
        controller_obj = getattr(ctrl_callable, "_mppi_controller", None)
    except Exception as exc:
        return _failure_result(
            Delta_s_factor=Delta_s_factor,
            n_onsets=n_onsets,
            u_target=u_target,
            kappa_per_onset=kappa_per_onset,
            homochiral=homochiral,
            V_bar_c=V_bar_c,
            seed=seed,
            status=f"controller_init_fail:{exc!r}",
            s95_at_u=s95_at_u,
            Delta_s_target=Delta_s_target,
        )

    # ---- 3. Current vector (head-on, θ_c = π; default V_bar_c = 0) --------
    V_c_world = (
        float(V_bar_c * np.cos(_THETA_C_RAD)),
        float(V_bar_c * np.sin(_THETA_C_RAD)),
    )

    # ---- 4. RNG -----------------------------------------------------------
    rng = np.random.Generator(np.random.PCG64(int(seed)))

    # ---- 5. Initial state + warm-up MPPI tick -----------------------------
    state = np.array([0.0, 0.0, 0.0, float(u_target), 0.0], dtype=np.float64)
    n_steps = int(round(t_end / dt))

    e_perp_arr = np.full(n_steps, np.nan, dtype=np.float64)
    achieved_kappa_arr = np.full(n_steps, np.nan, dtype=np.float64)
    s_arr = np.full(n_steps, np.nan, dtype=np.float64)
    lat_arr = np.full(n_steps, np.nan, dtype=np.float64)
    cost_std_arr = np.full(n_steps, np.nan, dtype=np.float64)
    status = "ok"
    terminated_at_arc_complete = False

    try:
        _ = ctrl_callable(
            state, path_callable, rng=rng,
            frenet=frenet_diag, frenet_cost=frenet_cost,
        )
    except Exception as exc:
        return _failure_result(
            Delta_s_factor=Delta_s_factor,
            n_onsets=n_onsets,
            u_target=u_target,
            kappa_per_onset=kappa_per_onset,
            homochiral=homochiral,
            V_bar_c=V_bar_c,
            seed=seed,
            status=f"warmup_fail:{exc!r}",
            s95_at_u=s95_at_u,
            Delta_s_target=Delta_s_target,
        )

    # ---- 6. Closed-loop integration ---------------------------------------
    t_run_0 = time.perf_counter()
    collision_triggered = False
    lost_triggered = False
    completed_steps = 0

    for k in range(n_steps):
        # 6a. Controller tick.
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

        # 6b. Frenet projection (logged).
        try:
            s_log, e_perp, e_psi = frenet_diag.project(
                (float(state[0]), float(state[1]), float(state[2]))
            )
        except FrenetFrame.FrenetSingularity:
            status = "singular"
            break
        e_perp_arr[k] = e_perp
        s_arr[k] = s_log

        # 6c. Achieved κ = |r| / max(u, ε).
        u_state = float(state[3])
        r_state = float(state[4])
        achieved_kappa_arr[k] = abs(r_state) / max(u_state, 1e-6)

        # 6d. Arc-complete early termination.
        if terminate_at_arc_complete and s_log >= total_length - _ARC_END_EPSILON:
            terminated_at_arc_complete = True
            completed_steps = k + 1
            break

        # 6e. Failure flags.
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

        # 6f. Step the plant (speed-aware r-cap wall).
        try:
            state = step_horizontal(
                state,
                u_cmd=float(u_apply[0]),
                r_cmd=float(u_apply[1]),
                cfg=auv_cfg,
                dt=dt,
                phi_auv_for_r_cap=phi_auv,
            )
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

    sup_e_perp = (
        float(np.max(np.abs(finite_e))) if finite_e.size > 0 else float("nan")
    )
    max_kappa = (
        float(np.max(finite_kappa)) if finite_kappa.size > 0 else float("nan")
    )
    warmup_idx = min(200, max(0, finite_kappa.size // 4))
    if finite_kappa.size > warmup_idx:
        mean_kappa = float(np.median(finite_kappa[warmup_idx:]))
    elif finite_kappa.size > 0:
        mean_kappa = float(np.median(finite_kappa))
    else:
        mean_kappa = float("nan")

    # ---- 7b. Arc-window metrics (shared with c1_probe) --------------------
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
            arc_mean_kappa = float(np.median(kappa_arc_finite))
            arc_max_kappa = float(np.max(kappa_arc_finite))
        else:
            arc_mean_kappa = float("nan")
            arc_max_kappa = float("nan")
    else:
        arc_sup_e_perp = float("nan")
        arc_mean_kappa = float("nan")
        arc_max_kappa = float("nan")

    # ---- 7c. Per-onset peak |e_⊥| (non-accumulation diagnostic) -----------
    # For onset i (i ∈ [0, n_onsets)), find max |e_⊥| in the window
    # [onset_s_starts[i], onset_s_starts[i] + Delta_s_target). The window
    # may extend beyond total_length for the final onset — clip there.
    max_e_perp_at_onset: List[float] = []
    for i in range(int(n_onsets)):
        s_lo = float(onset_s_starts[i])
        s_hi = float(min(s_lo + Delta_s_target, total_length))
        window_mask = (
            s_finite_mask
            & (s_arr >= s_lo)
            & (s_arr < s_hi)
        )
        if not np.any(window_mask):
            max_e_perp_at_onset.append(float("nan"))
            continue
        e_window = e_perp_arr[window_mask]
        e_window_finite = e_window[np.isfinite(e_window)]
        if e_window_finite.size == 0:
            max_e_perp_at_onset.append(float("nan"))
        else:
            max_e_perp_at_onset.append(float(np.max(np.abs(e_window_finite))))

    finite_onset_peaks = np.asarray(
        [v for v in max_e_perp_at_onset if np.isfinite(v)],
        dtype=np.float64,
    )
    if finite_onset_peaks.size > 0:
        sup_e_perp_per_onset_mean = float(np.mean(finite_onset_peaks))
        sup_e_perp_per_onset_max = float(np.max(finite_onset_peaks))
    else:
        sup_e_perp_per_onset_mean = float("nan")
        sup_e_perp_per_onset_max = float("nan")

    if finite_lat.size > 0:
        p50_lat = float(np.quantile(finite_lat, 0.50))
        p90_lat = float(np.quantile(finite_lat, 0.90))
        cost_std_mean = (
            float(np.mean(finite_cost)) if finite_cost.size > 0 else float("nan")
        )
    else:
        p50_lat = float("nan")
        p90_lat = float("nan")
        cost_std_mean = float("nan")

    if finite_e.size > 0 and np.max(np.abs(finite_e)) > _COLLISION_E_PERP:
        collision_triggered = True
    if finite_e.size > 0 and np.max(np.abs(finite_e)) > _LOST_E_PERP:
        lost_triggered = True
    if status != "ok":
        lost_triggered = True

    return {
        # --- Axis echos ----------------------------------------------------
        "Delta_s_factor": float(Delta_s_factor),
        "n_onsets": int(n_onsets),
        "u_target": float(u_target),
        "kappa_per_onset": float(kappa_per_onset),
        "homochiral": bool(homochiral),
        "V_bar_c": float(V_bar_c),
        "seed": int(seed),
        # --- Derived path parameters --------------------------------------
        "Delta_s_target": float(Delta_s_target),
        "s95_at_u": float(s95_at_u),
        # --- Whole-trajectory metrics --------------------------------------
        "sup_e_perp": sup_e_perp,
        "max_achieved_kappa": max_kappa,
        "mean_achieved_kappa": mean_kappa,
        # --- Arc-window metrics (shared with c1_probe) --------------------
        "arc_sup_e_perp": arc_sup_e_perp,
        "arc_mean_achieved_kappa": arc_mean_kappa,
        "arc_max_achieved_kappa": arc_max_kappa,
        "n_arc_steps": int(n_arc_steps),
        "terminated_at_arc_complete": bool(terminated_at_arc_complete),
        "lead_in_length": float(lead_in_length),
        # --- Per-onset diagnostics (non-accumulation core) ----------------
        "max_e_perp_at_onset": list(max_e_perp_at_onset),
        "sup_e_perp_per_onset_mean": sup_e_perp_per_onset_mean,
        "sup_e_perp_per_onset_max": sup_e_perp_per_onset_max,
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
    """Dispatcher-compatible entry: unpack anchor dict → simulate_non_accumulation.

    The dispatcher merges (anchor_base ∪ row's grid point) into
    ``anchor_yaml_dict`` and calls this with ``(anchor, phi, seed)``.
    The grid axes are:

        Delta_s_factor, n_onsets, u_target, kappa_per_onset, homochiral

    plus per-row ``seed``. The yaml's ``sim`` block provides ``t_end``,
    ``dt``, ``terminate_at_arc_complete``, ``V_bar_c``, ``lead_in_length``.

    Schema placeholders (``STAGE_01_COLUMNS``) are added so the parquet
    validator passes (mirrors c1_probe.simulate_for_dispatcher).
    """
    sim_block = anchor_yaml_dict.get("sim", {}) or {}
    result = simulate_non_accumulation(
        Delta_s_factor=float(anchor_yaml_dict["Delta_s_factor"]),
        n_onsets=int(anchor_yaml_dict["n_onsets"]),
        u_target=float(anchor_yaml_dict["u_target"]),
        kappa_per_onset=float(anchor_yaml_dict["kappa_per_onset"]),
        homochiral=bool(anchor_yaml_dict["homochiral"]),
        seed=int(seed),
        phi_auv=phi_auv,
        anchor_dict=anchor_yaml_dict,
        V_bar_c=float(sim_block.get("V_bar_c", 0.0)),
        t_end=float(sim_block.get("t_end", 90.0)),
        dt=float(sim_block.get("dt", 0.01)),
        terminate_at_arc_complete=bool(
            sim_block.get("terminate_at_arc_complete", True)
        ),
        lead_in_length=float(sim_block.get("lead_in_length", _LEAD_IN_LEN)),
    )

    # --- Schema placeholders (STAGE_01_COLUMNS compat) --------------------
    # MPPI-only scenario: lambda/Sigma_scale/K/H come from the anchor.
    mppi_base = anchor_yaml_dict.get("mppi_base", {}) or {}
    result.setdefault(
        "lambda", float(anchor_yaml_dict.get("lambda", float("nan")))
    )
    result.setdefault(
        "Sigma_scale", float(anchor_yaml_dict.get("Sigma_scale", 1.0))
    )
    result.setdefault("K", int(anchor_yaml_dict.get("K", -1)))
    result.setdefault("H", int(anchor_yaml_dict.get("H", -1)))

    # Columns that this scenario doesn't naturally emit. The parquet schema
    # validator requires finite values on status='ok' rows.
    if "median_e_perp_abs" not in result:
        result["median_e_perp_abs"] = float("nan")
    if "mppi_latency_mean" not in result:
        result["mppi_latency_mean"] = result.get(
            "mppi_latency_p50", float("nan")
        )
    if "n_nan" not in result:
        result["n_nan"] = 0
    if "anchor_hash" not in result:
        result["anchor_hash"] = ""

    # Defensive: arc-window fields always emitted by simulate_non_accumulation
    # (kept here to mirror c1_probe.simulate_for_dispatcher convention).
    result.setdefault("arc_sup_e_perp", float("nan"))
    result.setdefault("arc_mean_achieved_kappa", float("nan"))
    result.setdefault("arc_max_achieved_kappa", float("nan"))
    result.setdefault("n_arc_steps", 0)
    result.setdefault("terminated_at_arc_complete", False)
    result.setdefault("lead_in_length", float(_LEAD_IN_LEN))
    # Defensive: per-onset non-accumulation fields.
    result.setdefault("max_e_perp_at_onset", [])
    result.setdefault("sup_e_perp_per_onset_mean", float("nan"))
    result.setdefault("sup_e_perp_per_onset_max", float("nan"))
    result.setdefault("Delta_s_target", float("nan"))
    result.setdefault("s95_at_u", float("nan"))
    # Schema requires finite values for status='ok'; mirror c1_probe non-MPPI
    # zero-sentinel pattern only when latency is NaN (here MPPI-only, so
    # latency should be finite — but keep defensive).
    if not np.isfinite(result.get("mppi_latency_p50", float("nan"))):
        result["mppi_latency_p50"] = 0.0
        result["mppi_latency_p90"] = 0.0
        result["mppi_latency_mean"] = 0.0
        result["mppi_cost_std_mean"] = 0.0
    return result


# ---------------------------------------------------------------------------
# Module __main__ smoke.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import yaml
    from sim_python.models.phi_auv import PhiAUV

    phi = PhiAUV()

    # Load the nominal anchor → nested mppi_base.
    _nom = yaml.safe_load(open("sim_python/configs/nominal_anchor.yaml"))
    smoke_anchor_dict = {
        "lambda": float(_nom["lambda"]),
        "Sigma_scale": 1.0,  # Sigma_diag already post-scale in nominal_anchor
        "K": int(_nom["K"]),
        "H": int(_nom["H"]),
        "mppi_base": {
            "Sigma_diag_base": list(_nom["Sigma_diag"]),
            "rollout_dt": float(_nom["rollout_dt"]),
            "cost_w": dict(_nom["cost_w"]),
        },
    }

    u_target_smoke = 1.5
    s95_smoke = phi.s95(u_target_smoke)
    print(
        f"[c2_non_accumulation smoke] s95(u={u_target_smoke}) = {s95_smoke:.4f} m "
        f"(T6 lookup; Δs_factor=1.5 → Δs={1.5*s95_smoke:.4f} m)"
    )
    print()

    # ---- Safe regime: Δs_factor=1.5, n_onsets=5, homochiral=True --------
    # Δs ≥ s95 ⇒ non-accumulation. Expected: sup_e_perp_per_onset_max of
    # the benign-tracking baseline order.
    print("[safe regime: Δs_factor=1.5, n=5, homochiral=True]")
    t0 = time.perf_counter()
    res_safe = simulate_non_accumulation(
        Delta_s_factor=1.5,
        n_onsets=5,
        u_target=u_target_smoke,
        kappa_per_onset=0.05,
        homochiral=True,
        seed=42,
        phi_auv=phi,
        anchor_dict=smoke_anchor_dict,
        V_bar_c=0.0,
        t_end=60.0,
        dt=0.01,
    )
    elapsed_safe = time.perf_counter() - t0
    print(
        f"  wall={elapsed_safe:5.2f}s status={res_safe['status']:>6s} "
        f"sup_e⊥={res_safe['sup_e_perp']:+.4f}m "
        f"arc_sup_e⊥={res_safe['arc_sup_e_perp']:+.4f}m"
    )
    print(
        f"  per-onset peaks: mean={res_safe['sup_e_perp_per_onset_mean']:+.4f}m "
        f"max={res_safe['sup_e_perp_per_onset_max']:+.4f}m  "
        f"n_arc={res_safe['n_arc_steps']:4d} "
        f"term_arc={res_safe['terminated_at_arc_complete']}"
    )
    print(f"  per-onset list: {[f'{v:.4f}' for v in res_safe['max_e_perp_at_onset']]}")
    assert res_safe["status"] == "ok", (
        f"safe regime status: {res_safe['status']}"
    )
    assert np.isfinite(res_safe["sup_e_perp"]), "safe sup_e_perp must be finite"
    assert len(res_safe["max_e_perp_at_onset"]) == 5, (
        f"max_e_perp_at_onset length: {len(res_safe['max_e_perp_at_onset'])}"
    )
    print()

    # ---- Accumulation regime: Δs_factor=0.3, n_onsets=10, homochiral=True
    # Δs ≪ s95 + homochiral ⇒ amplitude accumulates with n_onsets.
    print("[accumulation regime: Δs_factor=0.3, n=10, homochiral=True]")
    t0 = time.perf_counter()
    res_acc = simulate_non_accumulation(
        Delta_s_factor=0.3,
        n_onsets=10,
        u_target=u_target_smoke,
        kappa_per_onset=0.05,
        homochiral=True,
        seed=42,
        phi_auv=phi,
        anchor_dict=smoke_anchor_dict,
        V_bar_c=0.0,
        t_end=60.0,
        dt=0.01,
    )
    elapsed_acc = time.perf_counter() - t0
    print(
        f"  wall={elapsed_acc:5.2f}s status={res_acc['status']:>6s} "
        f"sup_e⊥={res_acc['sup_e_perp']:+.4f}m "
        f"arc_sup_e⊥={res_acc['arc_sup_e_perp']:+.4f}m"
    )
    print(
        f"  per-onset peaks: mean={res_acc['sup_e_perp_per_onset_mean']:+.4f}m "
        f"max={res_acc['sup_e_perp_per_onset_max']:+.4f}m  "
        f"n_arc={res_acc['n_arc_steps']:4d} "
        f"term_arc={res_acc['terminated_at_arc_complete']}"
    )
    print(f"  per-onset list: {[f'{v:.4f}' for v in res_acc['max_e_perp_at_onset']]}")
    assert len(res_acc["max_e_perp_at_onset"]) == 10, (
        f"max_e_perp_at_onset length: {len(res_acc['max_e_perp_at_onset'])}"
    )
    print()

    # ---- Comparison summary ----------------------------------------------
    print("[D20 hypothesis check (qualitative)]")
    print(
        f"  Safe per-onset max:         {res_safe['sup_e_perp_per_onset_max']:+.4f} m"
    )
    print(
        f"  Accumulation per-onset max: {res_acc['sup_e_perp_per_onset_max']:+.4f} m"
    )
    if (
        np.isfinite(res_safe["sup_e_perp_per_onset_max"])
        and np.isfinite(res_acc["sup_e_perp_per_onset_max"])
    ):
        ratio = res_acc["sup_e_perp_per_onset_max"] / max(
            res_safe["sup_e_perp_per_onset_max"], 1e-9
        )
        print(
            f"  ratio (accumulation / safe) = {ratio:.2f}  "
            f"(D20 expects accumulation ≳ safe in single-seed smoke; "
            f"full sweep needed for Spearman ρ test)"
        )

    # ---- Dispatcher wrapper smoke ----------------------------------------
    print()
    print("[simulate_for_dispatcher smoke]")
    dispatcher_anchor = dict(smoke_anchor_dict)
    dispatcher_anchor.update({
        "Delta_s_factor": 1.0,
        "n_onsets": 3,
        "u_target": 1.5,
        "kappa_per_onset": 0.05,
        "homochiral": False,
        "sim": {
            "t_end": 30.0, "dt": 0.01,
            "terminate_at_arc_complete": True,
            "V_bar_c": 0.0,
            "lead_in_length": 5.0,
        },
    })
    res_dispatch = simulate_for_dispatcher(dispatcher_anchor, phi, seed=43)
    print(
        f"  status={res_dispatch['status']} "
        f"sup_e⊥={res_dispatch['sup_e_perp']:+.4f}m "
        f"per-onset_max={res_dispatch['sup_e_perp_per_onset_max']:+.4f}m"
    )
    # Schema placeholders must be present.
    for col in ("lambda", "Sigma_scale", "K", "H",
                "median_e_perp_abs", "mppi_latency_mean", "n_nan",
                "anchor_hash"):
        assert col in res_dispatch, (
            f"dispatcher result missing schema placeholder {col!r}"
        )
    print(f"  Schema placeholders OK: lambda={res_dispatch['lambda']} "
          f"K={res_dispatch['K']} H={res_dispatch['H']}")
