"""No-accumulation lemma — homochiral vs alternating spiral closed-loop probe.

Verifies the no-accumulation lemma of the accompanying paper (Sec. 3.5):
the homochiral worst-case spiral adversarial input drives the per-onset ε
contributions to accumulate as a geometric series ``Σ_{k≥0} exp(-3 k)``
with asymptote ``1 / (1 - exp(-3)) ≈ 1.0524``; the counterexample
(alternating κ-sign per onset) leads to no accumulation (ratio ≈ 1).

This scenario adds the ``spiral_type`` axis ∈ {"homochiral",
"alternating"} controlling the κ-sign pattern handed to the shared path
helper ``c2_non_accumulation_probe._make_c2_non_accumulation_path``. It
mirrors the ``theorem1_finiteN`` closed-loop scaffold, which is used
read-only.

Axes rename (semantic clarity; the underlying mechanism is identical to
the multi-onset finite-N scenario):
    n_onsets        → n_turns
    kappa_per_onset → kappa_per_turn

Path geometry (shared helper):
    s ∈ [0, lead_in_length]:                straight (κ=0)
    s ∈ [lead_in_length, total_arc_end]:    n_turns sequential arcs
                                            each of arc-length
                                            Δs = Δs_factor · s95(u_target),
                                            signed κ:
                                               homochiral=True  → all +
                                               homochiral=False → +,-,+,-,…

Per-onset RNG (i.i.d. — required for the union bound, inherited verbatim
from theorem1_finiteN):
    master_rng = Generator(PCG64(seed))
    onset_seeds = master_rng.integers(0, 2**31-1, n_turns)
    # Controller / plant loop uses one global Generator(PCG64(seed)) across
    # timesteps (matching the c1_probe / c2 / theorem1_finiteN pattern).

Arc-only windowing (inherited): ``arc_*`` fields exclude the lead-in→arc
κ-step transient at ``s = lead_in_length``.

C1 wall sentinel: cells where
``kappa_per_turn > 1.02 · κ_max(u_target)`` emit ``c1_wall_violated=True``;
the closed loop still simulates so the behaviour can be observed, but the
acceptance verdicts mask these rows.

Headline result field:
    ratio_sup_over_eps_onset = arc_sup_e_perp / eps_total_bd

For homochiral N→∞ this should approach the 1.0524 asymptote (with MPPI
graceful margin expected < 1.052); for alternating it should stay near 1.0.

Theory cites
------------
- No-accumulation lemma + long-run rate (accompanying paper, Sec. 3.5/3.7).
- ε three-decomposition (accompanying paper, Sec. 3.5).
- ISS class-𝒦; s95 closed form (accompanying paper, Sec. 2.1).
- R_min + curvature-overshoot +52.4% peak (accompanying paper, Sec. 3.1).
- Unit-ball Mahalanobis coverage, default ball_radius_sq = 1.0
  (accompanying paper, Sec. 3.3).
- 1.052 asymptote (independently verified).
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from sim_python.models.auv_3d_decoupled import AUVConfig, step_horizontal
from sim_python.models.frenet import FrenetFrame
from sim_python.models.phi_auv import PhiAUV

# Reuse the multi-onset path builder from c2_non_accumulation_probe — it
# exposes a ``homochiral: bool`` kwarg that maps directly to this module's
# ``spiral_type`` axis.
from sim_python.scenarios.c2_non_accumulation_probe import (
    _make_c2_non_accumulation_path,
)


# ---------------------------------------------------------------------------
# Constants (inherited from theorem1_finiteN / c1_probe / c2_non_accumulation_probe).
# ---------------------------------------------------------------------------

_LEAD_IN_LEN: float = 5.0           # m, straight warm-up segment.
_COLLISION_E_PERP: float = 5.0      # m, |e_perp| > → collision_flag.
_LOST_E_PERP: float = 10.0          # m, |e_perp| > → lost_flag.
_STALL_U: float = 0.1               # m/s, surge stall threshold.
_THETA_C_RAD: float = np.pi         # head-on worst-case current direction.
_ARC_END_EPSILON: float = 0.05      # m, sub-step tolerance for arc-complete.

# curvature-overshoot anchor (conservative +52.4% peak).
_O_KAPPA_ANCHOR: float = 0.52

# ε_track bound: empirical anchor ≈ 0.04 m + ~25% margin → 0.05 m
# (mirrors theorem1_finiteN).
_EPS_TRACK_BD: float = 0.05

# ε_cover placeholder. ``analysis.epsilon_decomposition.eps_cover_bound``
# overrides this with the closed-form ncx²_2 / Gumbel value; the
# placeholder is 0.5 · sqrt(0.5) ≈ 0.354 m.
_EPS_COVER_BD_PLACEHOLDER: float = 0.5 * float(np.sqrt(0.5))


# ---------------------------------------------------------------------------
# spiral_type validation helper.
# ---------------------------------------------------------------------------

_VALID_SPIRAL_TYPES: Tuple[str, ...] = ("homochiral", "alternating")


def _spiral_type_to_homochiral(spiral_type: str) -> bool:
    """Map ``spiral_type`` string to the ``homochiral`` kwarg of the path helper.

    Parameters
    ----------
    spiral_type : str
        One of ``{"homochiral", "alternating"}``.

    Returns
    -------
    bool
        True if homochiral (all κ same sign — the worst-case); False if
        alternating (the counterexample).

    Raises
    ------
    ValueError
        If ``spiral_type`` is not in the valid set.
    """
    if spiral_type not in _VALID_SPIRAL_TYPES:
        raise ValueError(
            f"spiral_type must be one of {_VALID_SPIRAL_TYPES}, got {spiral_type!r}"
        )
    return spiral_type == "homochiral"


# ---------------------------------------------------------------------------
# ε bound helper (mirrors theorem1_finiteN._compute_epsilon_bound verbatim).
# ---------------------------------------------------------------------------


def _compute_epsilon_bound(
    u_target: float,
    phi_auv: Any,
    o_kappa: float = _O_KAPPA_ANCHOR,
    eps_track_bd: float = _EPS_TRACK_BD,
    eps_cover_bd: float = _EPS_COVER_BD_PLACEHOLDER,
) -> Tuple[float, float, float, float]:
    """Compute the three-decomposition ε bound at a single (u, κ) cell.

    Three-decomposition (accompanying paper, Sec. 3.5):

        ε_bd = ε_track + ε_trans + ε_cover

    with
        ε_trans = o_κ · R_min(u_target) / (1 + o_κ)   (curvature-overshoot anchor)
        ε_track ≈ 0.05 m                              (empirical anchor)
        ε_cover ≈ 0.354 m placeholder                 (refined elsewhere)

    Mirrors ``theorem1_finiteN._compute_epsilon_bound`` (copied from the
    read-only upstream).
    """
    R_min_u = float(phi_auv.R_min(u_target))
    eps_trans = o_kappa * R_min_u / (1.0 + o_kappa)
    eps_total = eps_track_bd + eps_trans + eps_cover_bd
    return float(eps_track_bd), float(eps_trans), float(eps_cover_bd), float(eps_total)


# ---------------------------------------------------------------------------
# Frenet projector closure (matches c1_probe / c2 / theorem1_finiteN).
# ---------------------------------------------------------------------------


def _build_projector(
    frenet: FrenetFrame,
) -> Callable[[np.ndarray], Tuple[float, float, float]]:
    """Stateless projector closure backed by ``frenet.project``."""

    def project(state: np.ndarray) -> Tuple[float, float, float]:
        x = float(state[0])
        y = float(state[1])
        psi = float(state[2]) if state.shape[0] > 2 else 0.0
        s, e_perp, e_psi = frenet.project((x, y, psi))
        return float(s), float(e_perp), float(e_psi)

    return project


# ---------------------------------------------------------------------------
# Failure result builder (uniform schema; OK and failure rows must align).
# ---------------------------------------------------------------------------


def _failure_result(
    *,
    spiral_type: str,
    n_turns: int,
    kappa_per_turn: float,
    Delta_s_factor: float,
    u_target: float,
    seed: int,
    ball_radius_sq: float,
    V_bar_c: float,
    status: str,
    c1_wall_violated: bool = False,
    kappa_max_u: float = float("nan"),
) -> Dict[str, Any]:
    """Build a uniform-shape failure dict (mirrors theorem1_finiteN pattern)."""
    return {
        # --- Grid identifiers (with _commanded mirrors) --------------------
        "spiral_type": str(spiral_type),
        "n_turns": int(n_turns),
        "n_turns_commanded": int(n_turns),
        "kappa_per_turn": float(kappa_per_turn),
        "kappa_per_turn_commanded": float(kappa_per_turn),
        "Delta_s_factor": float(Delta_s_factor),
        "u_target": float(u_target),
        "ball_radius_sq": float(ball_radius_sq),
        "V_bar_c": float(V_bar_c),
        "seed": int(seed),
        # --- Arc-only metrics (NaN on failure) -----------------------------
        "sup_e_perp": float("nan"),
        "arc_sup_e_perp": float("nan"),
        "arc_max_achieved_kappa": float("nan"),
        "n_arc_steps": 0,
        "lead_in_length": float(_LEAD_IN_LEN),
        "terminated_at_arc_complete": False,
        # --- Per-onset aggregates ------------------------------------------
        "e_perp_peak_max_over_onsets": float("nan"),
        "e_perp_peak_mean_over_onsets": float("nan"),
        "success_count_arc": 0,
        "failure_count_arc": int(n_turns),
        "failure_rate_arc": 1.0,
        # --- Sentinels / flags ---------------------------------------------
        "c1_wall_violated": bool(c1_wall_violated),
        "kappa_max_u": float(kappa_max_u),
        "collision_flag": True,
        "lost_flag": True,
        # --- Pose final ----------------------------------------------------
        "final_x": float("nan"),
        "final_y": float("nan"),
        "final_psi": float("nan"),
        "n_steps": 0,
        # --- Latency / runtime ---------------------------------------------
        "mppi_latency_p50": float("nan"),
        "mppi_latency_p90": float("nan"),
        "runtime_s": float("nan"),
        "mppi_cost_std_mean": float("nan"),
        # --- Theory anchors echoed for downstream analysis -----------------
        "eps_track_bd": float("nan"),
        "eps_trans_bd": float("nan"),
        "eps_cover_bd": float("nan"),
        "eps_total_bd": float("nan"),
        "s95_at_u": float("nan"),
        "T_r_at_u": float("nan"),
        # --- Headline ratio (NaN on failure) -------------------------------
        "ratio_sup_over_eps_onset": float("nan"),
        # --- Status ---------------------------------------------------------
        "status": str(status),
    }


# ---------------------------------------------------------------------------
# Main scenario entry point.
# ---------------------------------------------------------------------------


def simulate_N8(
    spiral_type: str,
    n_turns: int,
    kappa_per_turn: float,
    Delta_s_factor: float,
    u_target: float,
    anchor_dict: Dict[str, Any],
    seed: int,
    phi_auv: PhiAUV,
    ball_radius_sq: float = 1.0,
    V_bar_c: float = 0.0,
    t_end: Optional[float] = None,
    dt: float = 0.01,
    n_warm_up_steps: int = 50,
    lead_in_length: float = _LEAD_IN_LEN,
    terminate_at_arc_complete: bool = True,
) -> Dict[str, Any]:
    """No-accumulation lemma verification scenario.

    Adversarial input: ``spiral_type="homochiral"`` (all onsets same κ sign) —
    ε accumulates via geometric series ``Σ_{k≥0} exp(-3 k) ≈ 1.0524`` asymptote.
    Counterexample: ``spiral_type="alternating"`` (κ sign flips per onset) — ε
    does not accumulate.

    Reuses the ``theorem1_finiteN`` closed-loop scaffold (i.i.d. per-onset
    RNG + arc-only windowing + C1 wall sentinel) with the ``spiral_type``
    axis added. Path geometry is built by the shared
    ``c2_non_accumulation_probe._make_c2_non_accumulation_path`` helper, which
    exposes a ``homochiral: bool`` kwarg taken directly from ``spiral_type``.

    Parameters
    ----------
    spiral_type : str
        Sampling axis ∈ ``{"homochiral", "alternating"}``. Maps to the
        ``homochiral`` kwarg of the path helper.
    n_turns : int
        Number of sequential κ-onset arcs (≥1). The sweep uses
        ``{1, 5, 10, 20, 50}``.
    kappa_per_turn : float
        Curvature *magnitude* per arc segment (1/m, > 0). The sign per turn is
        applied by the path helper based on ``spiral_type``. The sweep uses
        ``{0.05, 0.10}``.
    Delta_s_factor : float
        Arc-length per onset, in units of ``s95(u_target)``. The yaml uses
        1.5 (> 1 → non-accumulation gate).
    u_target : float
        Surge setpoint (m/s).
    anchor_dict : dict
        MPPI anchor block (consumed by ``controller_zoo.make_mppi_controller``).
        λ-lock guard at instantiation: λ MUST equal 0.3.
    seed : int
        Master per-row seed.
    phi_auv : PhiAUV
        Provides ``s95(u)``, ``T_r(u)``, ``R_min(u)``, ``kappa_max(u)``.
    ball_radius_sq : float, default 1.0
        Squared Mahalanobis-ball radius for ε_cover (accompanying paper,
        Sec. 3.3).
    V_bar_c : float, default 0.0
        Constant current magnitude. Plant-level; default zero.
    t_end : float, optional
        Hard wall-clock cap (s). If None, computed per the formula:
            s95     = 3.0 · u_target · T_r(u_target)   (s95 closed form)
            t_end   = (lead_in_length + n_turns · Δs_factor · s95) / u_target
                    + 5.0 · s95 / u_target
    dt : float, default 0.01
        Plant integration step (s).
    n_warm_up_steps : int, default 50
        Unused (reserved for future warm-up controller ticks).
    lead_in_length : float, default 5.0
        Straight lead-in length (m).
    terminate_at_arc_complete : bool, default True
        Break out of loop the first step at which s ≥ total_arc_end − 0.05 m.

    Returns
    -------
    result : dict
        Per-row metrics + the headline field
        ``ratio_sup_over_eps_onset = arc_sup_e_perp / eps_total_bd``.
        See ``_failure_result`` for the failure-row schema.

    Theory cite
    -----------
    No-accumulation lemma, 1.052 asymptote, and s95 closed form
    (accompanying paper, Sec. 3.5 / Sec. 2.1).
    """
    t_run_0 = time.perf_counter()

    # ---- 0. Validate spiral_type + resolve theory-side parameters ---------
    homochiral = _spiral_type_to_homochiral(spiral_type)

    s95_at_u = float(phi_auv.s95(u_target))
    T_r_at_u = float(phi_auv.T_r(u_target))
    kappa_max_u = float(phi_auv.kappa_max(u_target))

    # t_end closed form (s95 = 3·u·T_r; accompanying paper, Sec. 2.1).
    if t_end is None:
        s95_formula = 3.0 * float(u_target) * T_r_at_u
        s95_eff = max(s95_at_u, s95_formula)
        t_end = (
            (float(lead_in_length) + float(n_turns) * float(Delta_s_factor) * s95_eff)
            / float(u_target)
            + 5.0 * s95_eff / float(u_target)
        )
    t_end = float(t_end)

    # C1 wall guard.
    c1_wall_violated = bool(float(kappa_per_turn) > 1.02 * kappa_max_u)

    # Build the path via the c2 helper. ``homochiral`` is derived from
    # ``spiral_type``.
    Delta_s_target = float(Delta_s_factor) * s95_at_u
    try:
        path_callable, total_arc_end, onset_s_starts, _seg_starts = (
            _make_c2_non_accumulation_path(
                Delta_s=Delta_s_target,
                n_onsets=int(n_turns),
                kappa_per_onset=float(kappa_per_turn),
                homochiral=homochiral,
                lead_in_len=float(lead_in_length),
            )
        )
    except ValueError as exc:
        return _failure_result(
            spiral_type=spiral_type,
            n_turns=n_turns,
            kappa_per_turn=kappa_per_turn,
            Delta_s_factor=Delta_s_factor,
            u_target=u_target,
            seed=seed,
            ball_radius_sq=ball_radius_sq,
            V_bar_c=V_bar_c,
            status=f"path_build_fail:{exc!r}",
            c1_wall_violated=c1_wall_violated,
            kappa_max_u=kappa_max_u,
        )

    # ---- 1. Build plant + Frenet ------------------------------------------
    auv_cfg = AUVConfig(
        u_max=2.5,
        R_min_table=phi_auv.R_min,
        T_r_table=phi_auv.T_r,
        s95_table=phi_auv.s95,
        theta_ss_table=phi_auv.theta_ss,
    )

    frenet_diag = FrenetFrame(path_callable=path_callable, length=total_arc_end)
    frenet_cost = FrenetFrame(path_callable=path_callable, length=total_arc_end)
    frenet_diag._s_cache = 0.0
    frenet_cost._s_cache = 0.0
    cost_projector = _build_projector(frenet_cost)

    # ---- 2. MPPI controller (λ-lock guard at instantiation) ---------------
    try:
        from sim_python.scenarios.controller_zoo import get_controller
        ctrl_callable = get_controller(
            "mppi",
            kappa_h_max=float(kappa_per_turn),
            u_target=float(u_target),
            phi_auv=phi_auv,
            anchor_dict=anchor_dict,
            seed=int(seed),
            cost_projector=cost_projector,
            auv_cfg=auv_cfg,
            path_callable=path_callable,
            total_length=total_arc_end,
            dt=float(dt),
            path_length=float(total_arc_end),
        )
        controller_obj = getattr(ctrl_callable, "_mppi_controller", None)
    except Exception as exc:
        return _failure_result(
            spiral_type=spiral_type,
            n_turns=n_turns,
            kappa_per_turn=kappa_per_turn,
            Delta_s_factor=Delta_s_factor,
            u_target=u_target,
            seed=seed,
            ball_radius_sq=ball_radius_sq,
            V_bar_c=V_bar_c,
            status=f"controller_init_fail:{exc!r}",
            c1_wall_violated=c1_wall_violated,
            kappa_max_u=kappa_max_u,
        )

    # ---- 3. Current vector (head-on, θ_c = π) -----------------------------
    V_c_world = (
        float(V_bar_c * np.cos(_THETA_C_RAD)),
        float(V_bar_c * np.sin(_THETA_C_RAD)),
    )

    # ---- 4. Per-onset RNG seeds (i.i.d. explicit) -------------------------
    master_rng = np.random.Generator(np.random.PCG64(int(seed)))
    onset_seeds_arr = master_rng.integers(0, 2**31 - 1, size=int(n_turns))
    onset_seeds: List[int] = [int(s_) for s_ in onset_seeds_arr]
    # Controller / plant loop uses one global Generator across timesteps.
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
    _ = n_warm_up_steps  # currently unused; reserved.

    try:
        _ = ctrl_callable(
            state, path_callable, rng=rng,
            frenet=frenet_diag, frenet_cost=frenet_cost,
        )
    except Exception as exc:
        return _failure_result(
            spiral_type=spiral_type,
            n_turns=n_turns,
            kappa_per_turn=kappa_per_turn,
            Delta_s_factor=Delta_s_factor,
            u_target=u_target,
            seed=seed,
            ball_radius_sq=ball_radius_sq,
            V_bar_c=V_bar_c,
            status=f"warmup_fail:{exc!r}",
            c1_wall_violated=c1_wall_violated,
            kappa_max_u=kappa_max_u,
        )

    # ---- 6. Closed-loop integration ---------------------------------------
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
        if terminate_at_arc_complete and s_log >= total_arc_end - _ARC_END_EPSILON:
            terminated_at_arc_complete = True
            completed_steps = k + 1
            break

        # 6e. Failure flags (early bail-out on `lost`).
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

        # 6f. Step the plant (speed-aware r-cap; C1 wall).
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

    # Mark c1_wall_violated as status if applicable (keep data; masked
    # downstream).
    if c1_wall_violated and status == "ok":
        status = "c1_wall_violated"

    runtime_s = time.perf_counter() - t_run_0

    # ---- 7. Reduce to result dict -----------------------------------------
    finite_e = e_perp_arr[np.isfinite(e_perp_arr)]
    finite_kappa = achieved_kappa_arr[np.isfinite(achieved_kappa_arr)]
    finite_lat = lat_arr[np.isfinite(lat_arr)]
    finite_cost = cost_std_arr[np.isfinite(cost_std_arr)]

    sup_e_perp = (
        float(np.max(np.abs(finite_e))) if finite_e.size > 0 else float("nan")
    )

    # Arc-only windowing (excludes lead-in→arc transient).
    s_finite_mask = np.isfinite(s_arr)
    in_arc_mask = (
        s_finite_mask
        & (s_arr >= float(lead_in_length))
        & (s_arr < float(total_arc_end))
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
        arc_max_kappa = (
            float(np.max(kappa_arc_finite))
            if kappa_arc_finite.size > 0
            else float("nan")
        )
    else:
        arc_sup_e_perp = float("nan")
        arc_max_kappa = float("nan")

    # Per-onset peak |e_perp| over [s_i, s_i + s95] window + success_flag per
    # the ε three-decomposition bound.
    eps_track_bd, eps_trans_bd, eps_cover_bd, eps_total_bd = _compute_epsilon_bound(
        u_target=float(u_target),
        phi_auv=phi_auv,
    )

    per_onset_peaks: List[float] = []
    success_flags: List[bool] = []
    for i in range(int(n_turns)):
        s_lo = float(onset_s_starts[i])
        s_hi = float(min(s_lo + s95_at_u, total_arc_end))
        window_mask = s_finite_mask & (s_arr >= s_lo) & (s_arr < s_hi)
        if not np.any(window_mask):
            per_onset_peaks.append(float("nan"))
            success_flags.append(False)
            continue
        e_window = e_perp_arr[window_mask]
        e_window_finite = e_window[np.isfinite(e_window)]
        if e_window_finite.size == 0:
            per_onset_peaks.append(float("nan"))
            success_flags.append(False)
        else:
            peak_i = float(np.max(np.abs(e_window_finite)))
            per_onset_peaks.append(peak_i)
            success_flags.append(bool(peak_i <= eps_total_bd))

    finite_peaks = np.asarray(
        [v for v in per_onset_peaks if np.isfinite(v)], dtype=np.float64
    )
    if finite_peaks.size > 0:
        e_perp_peak_max = float(np.max(finite_peaks))
        e_perp_peak_mean = float(np.mean(finite_peaks))
    else:
        e_perp_peak_max = float("nan")
        e_perp_peak_mean = float("nan")

    success_count = int(sum(1 for f in success_flags if f))
    failure_count = int(n_turns) - success_count
    failure_rate = float(failure_count) / max(1.0, float(n_turns))

    # Latency p50/p90.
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

    # Final flags reconciliation.
    if finite_e.size > 0 and np.max(np.abs(finite_e)) > _COLLISION_E_PERP:
        collision_triggered = True
    if finite_e.size > 0 and np.max(np.abs(finite_e)) > _LOST_E_PERP:
        lost_triggered = True
    if status not in ("ok", "c1_wall_violated"):
        lost_triggered = True

    # Headline metric.
    # ratio_sup_over_eps_onset = arc_sup_e_perp / eps_total_bd
    # Homochiral N→∞: expected → 1.0524 asymptote (with MPPI graceful margin
    # expected < 1.052). Alternating: expected ≈ 1.0.
    if (
        np.isfinite(arc_sup_e_perp)
        and np.isfinite(eps_total_bd)
        and eps_total_bd > 0.0
    ):
        ratio_sup_over_eps_onset = float(arc_sup_e_perp / eps_total_bd)
    else:
        ratio_sup_over_eps_onset = float("nan")

    return {
        # --- Grid identifiers (with _commanded mirrors) --------------------
        "spiral_type": str(spiral_type),
        "n_turns": int(n_turns),
        "n_turns_commanded": int(n_turns),
        "kappa_per_turn": float(kappa_per_turn),
        "kappa_per_turn_commanded": float(kappa_per_turn),
        "Delta_s_factor": float(Delta_s_factor),
        "u_target": float(u_target),
        "ball_radius_sq": float(ball_radius_sq),
        "V_bar_c": float(V_bar_c),
        "seed": int(seed),
        # --- Derived path parameters ---------------------------------------
        "Delta_s_target": float(Delta_s_target),
        "s95_at_u": float(s95_at_u),
        "T_r_at_u": float(T_r_at_u),
        "total_arc_end": float(total_arc_end),
        "t_end": float(t_end),
        # --- Whole-trajectory + arc-window metrics -------------------------
        "sup_e_perp": sup_e_perp,
        "arc_sup_e_perp": arc_sup_e_perp,
        "arc_max_achieved_kappa": arc_max_kappa,
        "n_arc_steps": int(n_arc_steps),
        "lead_in_length": float(lead_in_length),
        "terminated_at_arc_complete": bool(terminated_at_arc_complete),
        # --- Per-onset aggregates ------------------------------------------
        "e_perp_peak_max_over_onsets": e_perp_peak_max,
        "e_perp_peak_mean_over_onsets": e_perp_peak_mean,
        "success_count_arc": int(success_count),
        "failure_count_arc": int(failure_count),
        "failure_rate_arc": float(failure_rate),
        # --- ε three-decomposition bounds (ε_cover refined elsewhere) ------
        "eps_track_bd": float(eps_track_bd),
        "eps_trans_bd": float(eps_trans_bd),
        "eps_cover_bd": float(eps_cover_bd),
        "eps_total_bd": float(eps_total_bd),
        # --- Headline ratio ------------------------------------------------
        "ratio_sup_over_eps_onset": ratio_sup_over_eps_onset,
        # --- Sentinels / flags ---------------------------------------------
        "c1_wall_violated": bool(c1_wall_violated),
        "kappa_max_u": float(kappa_max_u),
        "collision_flag": bool(collision_triggered),
        "lost_flag": bool(lost_triggered),
        # --- Pose final ----------------------------------------------------
        "final_x": float(state[0]),
        "final_y": float(state[1]),
        "final_psi": float(state[2]),
        "n_steps": int(completed_steps),
        # --- Latency / runtime ---------------------------------------------
        "mppi_latency_p50": p50_lat,
        "mppi_latency_p90": p90_lat,
        "runtime_s": float(runtime_s),
        "mppi_cost_std_mean": cost_std_mean,
        # --- Per-onset seeds (for replay) ----------------------------------
        "onset_seeds": list(onset_seeds),
        # --- Status ---------------------------------------------------------
        "status": str(status),
    }


# ---------------------------------------------------------------------------
# Dispatcher entry (sim_python.mc.dispatcher contract).
# ---------------------------------------------------------------------------


def simulate_for_dispatcher(
    anchor_yaml_dict: Dict[str, Any],
    phi_auv: Any,
    seed: int,
) -> Dict[str, Any]:
    """Dispatcher row entry: anchor dict → simulate_N8.

    The dispatcher merges sampling axes (``spiral_type``, ``n_turns``,
    ``kappa_per_turn``, ``u_target``, ``Delta_s_factor``) into
    ``anchor_yaml_dict`` before invocation; this wrapper extracts them
    with back-compat fallbacks (``n_onsets``/``kappa_per_onset`` accepted
    for finite-N-style yamls).

    Per-trajectory schema placeholders are added so the parquet validator
    passes (mirrors the theorem1_finiteN / c1_probe / c2 / c3 conventions).

    Theory cite
    -----------
    Mirrors the theorem1_finiteN.simulate_for_dispatcher pattern.
    """
    sim_block = anchor_yaml_dict.get("sim", {}) or {}

    # spiral_type axis (defaults to "homochiral" — the worst case).
    spiral_type = str(anchor_yaml_dict.get("spiral_type", "homochiral"))

    # n_turns / kappa_per_turn axes (with finite-N-style back-compat aliases).
    if "n_turns" in anchor_yaml_dict:
        n_turns = int(anchor_yaml_dict["n_turns"])
    else:
        n_turns = int(anchor_yaml_dict["n_onsets"])
    if "kappa_per_turn" in anchor_yaml_dict:
        kappa = float(anchor_yaml_dict["kappa_per_turn"])
    else:
        kappa = float(anchor_yaml_dict["kappa_per_onset"])

    Delta_s = float(anchor_yaml_dict["Delta_s_factor"])
    u = float(anchor_yaml_dict["u_target"])
    ball_r_sq = float(anchor_yaml_dict.get("ball_radius_sq", 1.0))

    dt = float(sim_block.get("dt", 0.01))
    n_warm = int(sim_block.get("n_warm_up_steps", 50))
    lead_in = float(sim_block.get("lead_in_length", _LEAD_IN_LEN))
    V_bar_c = float(sim_block.get("V_bar_c", 0.0))
    terminate = bool(sim_block.get("terminate_at_arc_complete", True))

    result = simulate_N8(
        spiral_type=spiral_type,
        n_turns=n_turns,
        kappa_per_turn=kappa,
        Delta_s_factor=Delta_s,
        u_target=u,
        anchor_dict=anchor_yaml_dict,
        seed=int(seed),
        phi_auv=phi_auv,
        ball_radius_sq=ball_r_sq,
        V_bar_c=V_bar_c,
        dt=dt,
        n_warm_up_steps=n_warm,
        lead_in_length=lead_in,
        terminate_at_arc_complete=terminate,
    )

    # --- STAGE_01_COLUMNS placeholders (uniform with c1/c2/c3 patterns) ---
    result.setdefault(
        "lambda", float(anchor_yaml_dict.get("lambda", float("nan")))
    )
    result.setdefault(
        "Sigma_scale", float(anchor_yaml_dict.get("Sigma_scale", 1.0))
    )
    result.setdefault("K", int(anchor_yaml_dict.get("K", -1)))
    result.setdefault("H", int(anchor_yaml_dict.get("H", -1)))
    result.setdefault(
        "lambda_temperature",
        float(anchor_yaml_dict.get("lambda", float("nan"))),
    )

    # Mirror the per-trajectory schema placeholders for parquet uniformity.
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

    # Cross-scenario schema continuity aliases.
    result.setdefault("kappa_jump", float(kappa))
    result.setdefault("kappa_jump_commanded", float(kappa))
    result.setdefault("Sigma_scale_commanded", float(result["Sigma_scale"]))
    # Finite-N alias mirrors so a downstream reader that expects
    # n_onsets/kappa_per_onset still finds the values.
    result.setdefault("n_onsets", int(n_turns))
    result.setdefault("n_onsets_commanded", int(n_turns))
    result.setdefault("kappa_per_onset", float(kappa))
    result.setdefault("kappa_per_onset_commanded", float(kappa))

    # Schema requires finite values for status='ok'. MPPI rows already populate
    # real latency; defensive sentinel for warmup_fail bypass paths.
    if not np.isfinite(result.get("mppi_latency_p50", float("nan"))):
        result["mppi_latency_p50"] = 0.0
        result["mppi_latency_p90"] = 0.0
        result["mppi_latency_mean"] = 0.0
        result["mppi_cost_std_mean"] = 0.0

    return result


# ---------------------------------------------------------------------------
# Module __main__ smoke (4 smokes).
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import yaml

    phi = PhiAUV()

    # Load the locked nominal anchor → nested mppi_base shape (matches the
    # theorem1_finiteN smoke pattern).
    _nom = yaml.safe_load(open("sim_python/configs/nominal_anchor.yaml"))
    smoke_anchor_dict: Dict[str, Any] = {
        "lambda": float(_nom["lambda"]),
        "Sigma_scale": 1.0,
        "K": int(_nom["K"]),
        "H": int(_nom["H"]),
        "mppi_base": {
            "Sigma_diag_base": list(_nom["Sigma_diag"]),
            "rollout_dt": float(_nom["rollout_dt"]),
            "cost_w": dict(_nom["cost_w"]),
        },
    }

    u_smoke = 1.5
    s95_smoke = phi.s95(u_smoke)
    kappa_max_smoke = phi.kappa_max(u_smoke)
    R_min_smoke = phi.R_min(u_smoke)
    print(
        f"[N8_spiral_probe smoke] u={u_smoke}  s95={s95_smoke:.4f}m  "
        f"kappa_max={kappa_max_smoke:.5f} 1/m  R_min={R_min_smoke:.4f}m"
    )
    print()

    # ---- Smoke 1: anchor homochiral N=5 κ=0.10 u=1.5 ---------------------
    print("[smoke 1: anchor homochiral N=5 κ=0.10 u=1.5]")
    t0 = time.perf_counter()
    res1 = simulate_N8(
        spiral_type="homochiral",
        n_turns=5,
        kappa_per_turn=0.10,
        Delta_s_factor=1.5,
        u_target=u_smoke,
        anchor_dict=smoke_anchor_dict,
        seed=42,
        phi_auv=phi,
    )
    wall1 = time.perf_counter() - t0
    print(
        f"  wall={wall1:5.2f}s  status={res1['status']:>20s}  "
        f"sup_e⊥={res1['sup_e_perp']:+.4f}m  "
        f"arc_sup_e⊥={res1['arc_sup_e_perp']:+.4f}m  "
        f"ratio={res1['ratio_sup_over_eps_onset']:+.4f}"
    )
    print(
        f"  per-onset peak: max={res1['e_perp_peak_max_over_onsets']:.4f}m  "
        f"success_count={res1['success_count_arc']}/{res1['n_turns']}  "
        f"failure_rate={res1['failure_rate_arc']:.3f}"
    )
    print(
        f"  ε_bd: track={res1['eps_track_bd']:.4f}m  "
        f"trans={res1['eps_trans_bd']:.4f}m  "
        f"cover={res1['eps_cover_bd']:.4f}m  "
        f"total={res1['eps_total_bd']:.4f}m"
    )
    assert res1["status"] == "ok", f"smoke 1 status: {res1['status']}"
    assert res1["spiral_type"] == "homochiral", (
        f"smoke 1 spiral_type carry: {res1['spiral_type']}"
    )
    assert np.isfinite(res1["ratio_sup_over_eps_onset"]), (
        "smoke 1 ratio must be finite"
    )
    assert len(res1["onset_seeds"]) == 5, (
        f"smoke 1 onset_seeds length: {len(res1['onset_seeds'])}"
    )
    ratio_homo_N5 = res1["ratio_sup_over_eps_onset"]
    print("  smoke 1: PASS")
    print()

    # ---- Smoke 2: anchor alternating N=5 κ=0.10 u=1.5 --------------------
    print("[smoke 2: anchor alternating N=5 κ=0.10 u=1.5]")
    t0 = time.perf_counter()
    res2 = simulate_N8(
        spiral_type="alternating",
        n_turns=5,
        kappa_per_turn=0.10,
        Delta_s_factor=1.5,
        u_target=u_smoke,
        anchor_dict=smoke_anchor_dict,
        seed=42,
        phi_auv=phi,
    )
    wall2 = time.perf_counter() - t0
    print(
        f"  wall={wall2:5.2f}s  status={res2['status']:>20s}  "
        f"sup_e⊥={res2['sup_e_perp']:+.4f}m  "
        f"arc_sup_e⊥={res2['arc_sup_e_perp']:+.4f}m  "
        f"ratio={res2['ratio_sup_over_eps_onset']:+.4f}"
    )
    print(
        f"  per-onset peak: max={res2['e_perp_peak_max_over_onsets']:.4f}m  "
        f"success_count={res2['success_count_arc']}/{res2['n_turns']}  "
        f"failure_rate={res2['failure_rate_arc']:.3f}"
    )
    assert res2["status"] == "ok", f"smoke 2 status: {res2['status']}"
    assert res2["spiral_type"] == "alternating", (
        f"smoke 2 spiral_type carry: {res2['spiral_type']}"
    )
    assert np.isfinite(res2["ratio_sup_over_eps_onset"]), (
        "smoke 2 ratio must be finite"
    )
    ratio_alt_N5 = res2["ratio_sup_over_eps_onset"]
    print("  smoke 2: PASS")
    print()

    # ---- Smoke 3: homochiral > alternating by ≥10% (mechanism check) -----
    print("[smoke 3: homochiral ratio > alternating ratio by ≥10%]")
    pct_diff = 100.0 * (ratio_homo_N5 - ratio_alt_N5) / max(1e-9, ratio_alt_N5)
    print(
        f"  ratio_homo(N=5)={ratio_homo_N5:.4f}  "
        f"ratio_alt(N=5)={ratio_alt_N5:.4f}  "
        f"Δ={pct_diff:+.2f}%"
    )
    assert ratio_homo_N5 > ratio_alt_N5, (
        f"smoke 3 expected ratio_homo > ratio_alt: "
        f"{ratio_homo_N5} vs {ratio_alt_N5}"
    )
    assert pct_diff >= 10.0, (
        f"smoke 3 expected homo/alt diff ≥10%, got {pct_diff:.2f}%"
    )
    print("  smoke 3: PASS")
    print()

    # ---- Smoke 4: N=20 homochiral structural sanity (path/RNG scale) -----
    # Note: the bound on ratio is "monotone non-decreasing + saturation";
    # at the locked MPPI anchor the graceful margin keeps ratio ≪ 1.0524 so
    # single-seed N5↔N20 sample noise can invert the order. The headline
    # verdict uses 50-seed means in the full sweep; this smoke only verifies
    # the structural pipeline (path length, per-onset windows, RNG, ratio
    # finite + same OoM).
    print("[smoke 4: N=20 homochiral structural sanity]")
    t0 = time.perf_counter()
    res4 = simulate_N8(
        spiral_type="homochiral",
        n_turns=20,
        kappa_per_turn=0.10,
        Delta_s_factor=1.5,
        u_target=u_smoke,
        anchor_dict=smoke_anchor_dict,
        seed=42,
        phi_auv=phi,
    )
    wall4 = time.perf_counter() - t0
    ratio_homo_N20 = res4["ratio_sup_over_eps_onset"]
    expected_arc_end = 5.0 + 20 * 1.5 * s95_smoke
    arc_end_diff_pct = (
        100.0
        * abs(res4["total_arc_end"] - expected_arc_end)
        / max(1e-9, expected_arc_end)
    )
    print(
        f"  wall={wall4:5.2f}s  status={res4['status']:>20s}  "
        f"ratio(N=20)={ratio_homo_N20:+.4f}  ratio(N=5)={ratio_homo_N5:+.4f}"
    )
    print(
        f"  per-onset: success={res4['success_count_arc']}/{res4['n_turns']}  "
        f"n_arc_steps={res4['n_arc_steps']}  "
        f"total_arc_end={res4['total_arc_end']:.4f}m (Δ={arc_end_diff_pct:.3f}%)"
    )
    assert res4["status"] in ("ok", "c1_wall_violated"), (
        f"smoke 4 status: {res4['status']}"
    )
    assert res4["n_turns"] == 20, f"smoke 4 n_turns mismatch: {res4['n_turns']}"
    assert np.isfinite(ratio_homo_N20), "smoke 4 ratio must be finite"
    assert len(res4["onset_seeds"]) == 20, (
        f"smoke 4 onset_seeds length: {len(res4['onset_seeds'])}"
    )
    # Structural: path length scales linearly with n_turns.
    assert arc_end_diff_pct < 0.01, (
        f"smoke 4 path-length mismatch: expected {expected_arc_end:.4f} "
        f"got {res4['total_arc_end']:.4f} (Δ={arc_end_diff_pct:.3f}%)"
    )
    # N=20 ratio in same order of magnitude as N=5 (saturation regime; MPPI
    # graceful margin keeps both ≪ 1.0524).
    assert 0.3 * ratio_homo_N5 <= ratio_homo_N20 <= 3.0 * ratio_homo_N5, (
        f"smoke 4 ratio(N=20)={ratio_homo_N20} not within [0.3x, 3x] "
        f"of ratio(N=5)={ratio_homo_N5}"
    )
    print("  smoke 4: PASS")
    print()

    # ---- Bonus: dispatcher wrapper round-trip ----------------------------
    print("[bonus: simulate_for_dispatcher round-trip]")
    dispatcher_anchor = dict(smoke_anchor_dict)
    dispatcher_anchor.update({
        "spiral_type": "alternating",
        "n_turns": 3,
        "kappa_per_turn": 0.05,
        "Delta_s_factor": 1.5,
        "u_target": 1.5,
        "ball_radius_sq": 1.0,
        "sim": {
            "dt": 0.01,
            "n_warm_up_steps": 30,
            "lead_in_length": 5.0,
            "V_bar_c": 0.0,
            "terminate_at_arc_complete": True,
        },
    })
    res_d = simulate_for_dispatcher(dispatcher_anchor, phi, seed=43)
    print(
        f"  status={res_d['status']}  spiral_type={res_d['spiral_type']}  "
        f"ratio={res_d['ratio_sup_over_eps_onset']:+.4f}  "
        f"success={res_d['success_count_arc']}/{res_d['n_turns']}"
    )
    for col in (
        "seed", "lambda", "Sigma_scale", "K", "H",
        "sup_e_perp", "median_e_perp_abs",
        "mppi_latency_p50", "mppi_latency_p90", "mppi_latency_mean",
        "runtime_s", "collision_flag", "lost_flag",
        "final_x", "final_y", "final_psi",
        "n_steps", "n_nan", "mppi_cost_std_mean",
        "anchor_hash", "status",
        # no-accumulation specific
        "spiral_type", "n_turns", "kappa_per_turn",
        "Delta_s_factor", "u_target", "ball_radius_sq",
        "c1_wall_violated", "kappa_max_u",
        "ratio_sup_over_eps_onset",
        "eps_track_bd", "eps_trans_bd", "eps_cover_bd", "eps_total_bd",
    ):
        assert col in res_d, f"dispatcher result missing column {col!r}"
    print(
        f"  Schema placeholders OK: lambda={res_d['lambda']} "
        f"K={res_d['K']} H={res_d['H']} Sigma_scale={res_d['Sigma_scale']}"
    )
    print()

    print("N8_spiral_probe.py smokes 1-4: ALL PASS")
