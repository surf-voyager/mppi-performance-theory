"""Sim-to-real C1-boundary (κ_h, u) grid on the Fossen torpedo.

Implements the single-simulation contract for the full-order HoloOcean plant
(truth = Fossen full-order REMUS-100 torpedo). This is the sim-to-real grid of
the accompanying paper, Sec. 5 (figure `fig_HO_sim_to_real`).

This runs the same (κ_h, u) C1-boundary grid as the reduced-order (Python)
simulation, but with HoloOcean's Fossen torpedo as the truth plant, to test
sim-to-real consistency and reach a ρ_fail > 0 regime. Each cell asks the locked
reduced-order MPPI anchor to track a circular path of constant signed curvature
`kappa_h_max` (preceded by a short straight lead-in) at surge setpoint
`u_target`; the speed-aware r-cap wall `κ_max(u) = 1/R_min(u)` (accompanying
paper, Sec. 3.1) lives in the MPPI internal model, while the Fossen plant
supplies whatever the torpedo can actually achieve — the reduced↔Fossen gap is
the *measurement*.

Reuse — import from the bring-up module (not re-implemented here)
----------------------------------------------------------------
`sim_holoocean.scenarios.mppi_ho_bringup` supplies the whole closed loop:
    build_torpedo_scenario  — Fossen REMUS-100 scenario dict (truth plant)
    AnchorSpec/_anchor_from_row/_build_controller — the shared MPPI wiring
        (mppi.MPPIController + FrenetQuadraticCost over the shared
         sim_python.models.auv_3d_decoupled.step_horizontal_vec + FrenetFrame)
    map_cmd_to_torpedo      — the reduced (u_cmd, r_cmd) → torpedo map
    make_projector          — the shared Frenet-cost projector closure
    convert_NWU_to_NED / FossenInterface / AGENT_NAME / holoocean guard
    state extraction        — z = (x, y, ψ, u, r) from DynamicsSensor
The only new code here is the path: a constant-curvature C1 path
(`make_c1_path`) replaces the fixed benign S-curve, and the grid axes
(kappa_h_max, u_target) replace the single benign cell.

Module dependencies
-------------------
Imports `mppi.*` + `sim_python.models` and reuses `mppi_ho_bringup`. The
reduced-order constant-curvature C1-probe scenario provides the path pattern,
re-implemented locally below (`make_c1_path`) rather than imported.

The plant is Fossen (HoloOcean); the MPPI internal model stays the reduced-order
Nomoto plant (never aligned to Fossen).

Failure flags (the same thresholds as the reduced-order run, for joinability)
-----------------------------------------------------------------------------
    collision_flag = |e_perp| > 5.0 m
    lost_flag      = |e_perp| > 10.0 m  OR  u < 0.1 m/s (stall)  OR  status != ok
    status ∈ {ok, lost, stalled, singular, nan_state, ...}
    max_achieved_kappa = max(|r| / max(u, 1e-6))   (post-saturation achieved κ)

This module requires the HoloOcean engine + GPU. A pure-arithmetic `__main__`
self-test (no holoocean) exercises only the constant-κ path geometry + the
summary-flag arithmetic.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# --- Reuse the bring-up closed loop wholesale -------------------------------
# These are the shared controller wiring + truth-plant builder + control map.
# Importing them keeps the MPPI controller + Fossen plant identical to the
# bring-up scenario; this module varies only the path (constant κ) + grid axes.
from sim_holoocean.scenarios.mppi_ho_bringup import (  # noqa: E501
    AGENT_NAME,
    AnchorSpec,
    PACKAGE_DEFAULT,
    TRAJ_COLUMNS,
    WORLD_DEFAULT,
    _PHI_AUV_AVAILABLE,
    _HOLOOCEAN_AVAILABLE,
    _anchor_from_row,
    _build_controller,
    build_torpedo_scenario,
    make_projector,
    map_cmd_to_torpedo,
)

# Shared controller-internal-model config (imported, identical reduced-order).
from sim_python.models.auv_3d_decoupled import AUVConfig
from sim_python.models.frenet import FrenetFrame

# PhiAUV is scipy-gated (see mppi_ho_bringup); guard so the pure-arithmetic
# __main__ self-test (path geometry only) still runs without scipy installed.
try:
    from sim_python.models.phi_auv import PhiAUV
except Exception:  # pragma: no cover - scipy may be absent
    PhiAUV = None  # type: ignore[assignment, misc]

# HoloOcean handles are imported via the bring-up module (guarded there). We
# import the live symbols here so this module stays importable when holoocean is
# absent (the __main__ self-test never touches holoocean).
try:  # pragma: no cover - holoocean may be absent
    from holoocean.fossen_dynamics import FossenInterface
    from holoocean.fossen_dynamics.helper_functions import convert_NWU_to_NED
    import holoocean
except Exception:  # pragma: no cover
    holoocean = None  # type: ignore[assignment]
    FossenInterface = None  # type: ignore[assignment]
    convert_NWU_to_NED = None  # type: ignore[assignment]


# ===========================================================================
# Constant-curvature C1 path — re-implemented from the C1-probe pattern.
#
# Re-implemented (not imported): the geometry below mirrors the reduced-order
# C1-probe path — a straight lead-in of length `lead_in_len` along +x, then a
# circular arc of constant signed curvature `kappa_h_max` for one full
# revolution.
#
# Theory cite: Dubins curvature-bounded reachable set (accompanying paper,
# Sec. 3.1); the circle of radius 1/κ_max is the tightest reachable arc
# (κ_max(u)=1/R_min(u)).
# ===========================================================================

#: Straight lead-in length (m), ≈5 m warm-up segment.
LEAD_IN_LEN: float = 5.0

#: Failure thresholds (the same as the reduced-order run, for joinability).
_COLLISION_E_PERP: float = 5.0   # m, |e_perp| > → collision_flag
_LOST_E_PERP: float = 10.0       # m, |e_perp| > → lost_flag
_STALL_U: float = 0.1            # m/s, u below this → lost_flag (stalled)


def make_c1_path(
    kappa_h_max: float,
    u_target: float,
    lead_in_len: float = LEAD_IN_LEN,
) -> Tuple[Callable[[float], Tuple[float, float, float, float]], float]:
    """Build a constant-curvature C1 path `(path_callable, total_length)`.

    Geometry (re-implemented from the reduced-order C1-probe path pattern, not
    imported): a straight segment of length `lead_in_len` along +x from the
    origin, then a circular arc of constant signed curvature `kappa_h_max` for
    one full revolution. The circle is centred at `(lead_in_len, sign·R)` with
    `R = 1/|kappa_h_max|`, `sign = +1` for a left turn (κ > 0). The tangent
    angle ψ_t advances at rate `kappa_h_max` from 0 at the lead-in/arc join:
        x(ds) = cx + R·sin(ψ_t),   y(ds) = cy − sign·R·cos(ψ_t),
        ψ_t   = kappa_h_max·ds,    ds = s − lead_in_len.
    Degenerate `kappa_h_max == 0` → a straight 100 m path (sanity only).

    `u_target` is accepted for interface symmetry with the grid axis but does
    not change the path geometry (the C1 wall is κ-vs-u, not a u-dependent
    path); the dispatcher / simulate layer sizes `t_end` to cover one
    revolution at `u_target` (see `simulate_grid_cell`).

    Parameters
    ----------
    kappa_h_max : float
        Commanded signed path curvature (1/m); circle radius R = 1/|κ|.
    u_target : float
        Surge setpoint (m/s); recorded for provenance, not used in geometry.
    lead_in_len : float, default LEAD_IN_LEN (5.0 m)
        Straight lead-in warm-up segment length (m).

    Returns
    -------
    path_callable : Callable
        `s ↦ (x, y, ψ_tangent, κ_signed)` over `s ∈ [0, total_length]`.
    total_length : float
        `lead_in_len + 2π·R` (one full lap) — or `lead_in_len + 100` if κ == 0.

    Theory cite
    -----------
    Dubins curvature-bounded reachable set (accompanying paper, Sec. 3.1;
    κ_max(u)=1/R_min); reduced-order C1-probe path pattern, re-implemented.
    """
    if kappa_h_max == 0.0:
        total_length = float(lead_in_len) + 100.0

        def path_straight(s: float) -> Tuple[float, float, float, float]:
            return (float(s), 0.0, 0.0, 0.0)

        return path_straight, total_length

    R = 1.0 / abs(kappa_h_max)
    sign = 1.0 if kappa_h_max > 0.0 else -1.0
    cx = float(lead_in_len)
    cy = sign * R
    total_length = float(lead_in_len) + 2.0 * np.pi * R

    def path(s: float) -> Tuple[float, float, float, float]:
        if s <= lead_in_len:
            # Straight lead-in along +x (κ = 0, y = 0, ψ = 0).
            return (float(s), 0.0, 0.0, 0.0)
        ds = s - lead_in_len
        psi_t = float(kappa_h_max * ds)
        x_s = cx + R * np.sin(psi_t)
        y_s = cy - sign * R * np.cos(psi_t)
        return (float(x_s), float(y_s), float(psi_t), float(kappa_h_max))

    return path, total_length


# ===========================================================================
# Closed-loop driver — the bring-up loop with the constant-κ path + (κ_h, u) axes.
#
# This re-uses the bring-up MPPI wiring (_build_controller) + truth-plant
# builder (build_torpedo_scenario) + control map (map_cmd_to_torpedo) + state
# extraction (convert_NWU_to_NED → z=(x,y,ψ,u,r)) + Fossen inner loop
# (FossenInterface.update → env.act → env.tick). The structure mirrors
# mppi_ho_bringup.simulate_mppi_ho; only the path + the C1 failure reduction
# differ (the failure thresholds + max_achieved_kappa, joinable to the
# reduced-order run).
# ===========================================================================


def _empty_traj() -> Dict[str, List[float]]:
    """Allocate an empty per-column trajectory accumulator (TRAJ_COLUMNS order)."""
    return {c: [] for c in TRAJ_COLUMNS}


def simulate_grid_cell(
    anchor: AnchorSpec,
    kappa_h_max: float,
    u_target: float,
    seed: int,
    *,
    scenario_cfg: Dict[str, Any],
    t_end: float,
    ticks_per_sec: int,
    dt_ctrl: float,
    phi_auv: Optional["PhiAUV"] = None,
    lead_in_len: float = LEAD_IN_LEN,
) -> Tuple[Any, Dict[str, Any]]:
    """Run one closed-loop MPPI + Fossen-torpedo episode on a constant-κ path.

    Mirrors `mppi_ho_bringup.simulate_mppi_ho` (the bring-up loop) with the
    constant-curvature path: `make_c1_path(kappa_h_max, u_target)`. The locked
    reduced-order MPPI (shared internal model + Frenet geometry) runs at
    `1/dt_ctrl` Hz; the HoloOcean Fossen torpedo integrates at `ticks_per_sec`
    Hz; each control tick holds the mapped torpedo command over
    `n_sub = round(dt_ctrl·tps)` Fossen sub-ticks (inner loop). Determinism:
    `PCG64(seed)`.

    Returns `(traj_df, summary_dict)` where `traj_df.columns == TRAJ_COLUMNS`
    and `summary_dict` carries the summary keys (sup_e_perp, collision_flag,
    lost_flag, status, max_achieved_kappa, mppi_latency_p50/p90/mean,
    kappa_h_max, u_target, seed). The dispatcher appends engine/config_hash/
    anchor axes.

    Theory cite: κ_max(u)=1/R_min wall (accompanying paper, Sec. 3.1); MPPI
    free-energy + Frenet cost (accompanying paper, Sec. 2.2); single-simulation
    contract; failure-flag thresholds re-implemented from the reduced-order
    C1-probe (join axes).
    """
    if not _HOLOOCEAN_AVAILABLE or holoocean is None:  # pragma: no cover
        raise RuntimeError(
            "holoocean unavailable — simulate_grid_cell requires a working "
            "HoloOcean install + GPU (run via sim_holoocean.mc.dispatcher)."
        )
    import pandas as pd  # local import: pandas is only needed on the run path

    if phi_auv is None:
        if PhiAUV is None:  # pragma: no cover - scipy present on the run path
            raise RuntimeError(
                "PhiAUV unavailable (scipy missing) — the run path was reached "
                "without a Φ_AUV instance."
            )
        phi_auv = PhiAUV()

    # ---- Reduced-model internal config (shared reduced-order plant tables) ----
    auv_cfg = AUVConfig(
        u_max=2.5,
        R_min_table=phi_auv.R_min,
        T_r_table=phi_auv.T_r,
        s95_table=phi_auv.s95,
        theta_ss_table=phi_auv.theta_ss,
    )

    # ---- Constant-κ C1 path + shared Frenet projector ------------------------
    path_callable, total_length = make_c1_path(
        kappa_h_max, u_target, lead_in_len=lead_in_len
    )
    frenet_diag = FrenetFrame(path_callable=path_callable, length=total_length)
    frenet_cost = FrenetFrame(path_callable=path_callable, length=total_length)
    # Warm-start the Newton projector at s=0 (vehicle start) so the default L/2
    # warm-start does not land deep in the arc and yield a spurious first-call
    # e_perp that locks the loop into immediate 'lost'.
    frenet_diag._s_cache = 0.0
    frenet_cost._s_cache = 0.0
    projector = make_projector(frenet_cost)

    # ---- MPPI controller (shared, identical to the reduced-order run) --------
    controller = _build_controller(anchor, phi_auv, auv_cfg, projector)
    rng = np.random.Generator(np.random.PCG64(int(seed)))

    # ---- HoloOcean env + Fossen interface (inner loop) -----------------------
    traj = _empty_traj()
    status = "ok"
    n_ctrl = int(round(t_end / dt_ctrl))
    n_sub = max(1, int(round(dt_ctrl * ticks_per_sec)))
    # The Fossen torpedo spins up from rest over several seconds (u→cruise by
    # ~t=8 s). The stall check (u<0.1) must not fire during that spin-up, only
    # after the vehicle has reached cruise once (a genuine mid-track stall in a
    # tight turn). Gate the stall flag on `spun_up` rather than a short time grace.
    spun_up = False
    spinup_thresh = 0.5 * float(u_target)
    # Per-step achieved-κ accumulator (post-saturation).
    achieved_kappa: List[float] = []
    arc_end_epsilon = 0.05  # m, sub-step tolerance for arc-complete early stop.

    with holoocean.make(
        scenario_cfg=scenario_cfg,
        show_viewport=False,
        ticks_per_sec=int(ticks_per_sec),
        frames_per_sec=False,
    ) as env:
        env.reset()
        fossen = FossenInterface([AGENT_NAME], scenario_cfg)
        fossen.set_u_control(AGENT_NAME, map_cmd_to_torpedo(anchor.u_target, 0.0))
        state = env.tick()

        # --- Warm-up MPPI tick (dropped from latency stats). -----------------
        dyn = state.get("DynamicsSensor")
        if dyn is None or not np.all(np.isfinite(dyn)):
            status = "nan_state"
        else:
            eta, nu = convert_NWU_to_NED(dyn)
            z = np.array([eta[0], eta[1], eta[5], nu[0], nu[5]], dtype=np.float64)
            try:
                _ = controller(z, projector, rng=rng)
            except FrenetFrame.FrenetSingularity:
                status = "singular"
            except Exception as exc:  # pragma: no cover
                status = f"warmup_fail:{exc!r}"

        # --- Control loop ----------------------------------------------------
        for kctrl in range(n_ctrl):
            if status != "ok":
                break
            dyn = state.get("DynamicsSensor")
            if dyn is None or not np.all(np.isfinite(dyn)):
                status = "nan_state"
                break
            eta, nu = convert_NWU_to_NED(dyn)
            # Reduced state estimate from the truth plant: x=eta[0], y=eta[1],
            # ψ=eta[5], u=nu[0] (body surge), r=nu[5] (yaw rate).
            z = np.array([eta[0], eta[1], eta[5], nu[0], nu[5]], dtype=np.float64)
            t_now = float(state.get("t", kctrl * dt_ctrl))

            # Frenet projection on the CURRENT state (logged diagnostics).
            try:
                s_log, e_perp, e_psi = frenet_diag.project(
                    (float(z[0]), float(z[1]), float(z[2]))
                )
            except FrenetFrame.FrenetSingularity:
                status = "singular"
                break

            # Achieved κ = |r| / max(u, ε) (post-saturation).
            # Accumulate only after spin-up so the tiny-u start does not inflate
            # max_achieved_kappa (the sim-to-real comparison metric).
            u_state = float(z[3])
            r_state = float(z[4])
            if u_state >= spinup_thresh:
                spun_up = True
            if spun_up:
                achieved_kappa.append(abs(r_state) / max(u_state, 1e-6))

            # Timed MPPI solve (latency datapoint).
            try:
                t0 = time.perf_counter()
                u_apply = controller(z, projector, rng=rng)
                lat_ms = (time.perf_counter() - t0) * 1e3
            except FrenetFrame.FrenetSingularity:
                status = "singular"
                break
            except Exception as exc:  # pragma: no cover
                status = f"mppi_fail:{exc!r}"
                break
            u_cmd = float(u_apply[0])
            r_cmd = float(u_apply[1])

            lc = controller.last_costs
            if lc is not None and np.isfinite(lc).all():
                cost_mean = float(np.mean(lc))
                cost_std = float(np.std(lc))
            else:
                cost_mean = float("nan")
                cost_std = float("nan")

            # Log the per-step row (TRAJ_COLUMNS order).
            traj["t"].append(t_now)
            traj["x"].append(float(z[0]))
            traj["y"].append(float(z[1]))
            traj["psi"].append(float(z[2]))
            traj["u"].append(u_state)
            traj["r"].append(r_state)
            traj["u_cmd"].append(u_cmd)
            traj["r_cmd"].append(r_cmd)
            traj["e_perp"].append(float(e_perp))
            traj["e_psi"].append(float(e_psi))
            traj["s"].append(float(s_log))
            traj["mppi_cost_mean"].append(cost_mean)
            traj["mppi_cost_std"].append(cost_std)
            traj["mppi_latency_ms"].append(float(lat_ms))

            # --- Early-out failure flags (bail on lost / stall). -------------
            if abs(e_perp) > _LOST_E_PERP:
                status = "lost"
                break
            if spun_up and u_state < _STALL_U:
                status = "stalled"
                break
            # Arc-complete early stop (one full lap done; avoids the extrapolation
            # tail diluting achieved-κ; status stays ok).
            if s_log >= total_length - arc_end_epsilon:
                break

            # --- Control mapping → set torpedo command. ----------------------
            u_torpedo = map_cmd_to_torpedo(u_cmd, r_cmd)
            fossen.set_u_control(AGENT_NAME, u_torpedo)

            # --- Advance Fossen n_sub ticks holding the command (inner loop). -
            broke = False
            for _ in range(n_sub):
                accel = fossen.update(AGENT_NAME, state)
                if not np.all(np.isfinite(accel)):
                    status = "nan_state"
                    broke = True
                    break
                env.act(AGENT_NAME, accel)
                state = env.tick()
                dyn_s = state.get("DynamicsSensor")
                if dyn_s is None or not np.all(np.isfinite(dyn_s)):
                    status = "nan_state"
                    broke = True
                    break
            if broke:
                break

    # ---- Reduce to summary scalars (joinable to the reduced-order run) -------
    traj_df = pd.DataFrame(traj, columns=TRAJ_COLUMNS)
    summary_dict = _reduce_summary(
        e_perp=np.asarray(traj["e_perp"], dtype=np.float64),
        latency_ms=np.asarray(traj["mppi_latency_ms"], dtype=np.float64),
        achieved_kappa=np.asarray(achieved_kappa, dtype=np.float64),
        status=status,
        kappa_h_max=kappa_h_max,
        u_target=u_target,
        seed=seed,
    )
    return traj_df, summary_dict


def _reduce_summary(
    *,
    e_perp: np.ndarray,
    latency_ms: np.ndarray,
    achieved_kappa: np.ndarray,
    status: str,
    kappa_h_max: float,
    u_target: float,
    seed: int,
) -> Dict[str, Any]:
    """Reduce per-step arrays → the summary dict (pure arithmetic).

    Failure flags use the same thresholds as the reduced-order run (joinability):
        collision_flag = sup|e_perp| > 5.0 m
        lost_flag      = sup|e_perp| > 10.0 m OR status != 'ok' (covers stall)
        status         echoed (ok/lost/stalled/singular/nan_state/...)
        max_achieved_kappa = max(|r|/max(u,1e-6)) over the run.
    Split out (no holoocean / no pandas) so the __main__ self-test can exercise
    the flag arithmetic on synthetic arrays.

    Theory cite: failure flags from the reduced-order C1-probe; single-simulation
    contract.
    """
    finite_e = e_perp[np.isfinite(e_perp)]
    finite_lat = latency_ms[np.isfinite(latency_ms)]
    finite_kappa = achieved_kappa[np.isfinite(achieved_kappa)]

    sup_e_perp = float(np.max(np.abs(finite_e))) if finite_e.size > 0 else float("nan")
    max_achieved_kappa = (
        float(np.max(finite_kappa)) if finite_kappa.size > 0 else float("nan")
    )
    if finite_lat.size > 0:
        latency_p50 = float(np.quantile(finite_lat, 0.50))
        latency_p90 = float(np.quantile(finite_lat, 0.90))
        latency_mean = float(np.mean(finite_lat))
    else:
        latency_p50 = latency_p90 = latency_mean = float("nan")

    collision_flag = bool(finite_e.size > 0 and np.max(np.abs(finite_e)) > _COLLISION_E_PERP)
    lost_flag = bool(
        (finite_e.size > 0 and np.max(np.abs(finite_e)) > _LOST_E_PERP)
        or (status != "ok")
    )

    return {
        "sup_e_perp": sup_e_perp,
        "collision_flag": collision_flag,
        "lost_flag": lost_flag,
        "status": str(status),
        "max_achieved_kappa": max_achieved_kappa,
        "mppi_latency_p50": latency_p50,
        "mppi_latency_p90": latency_p90,
        "mppi_latency_mean": latency_mean,
        "kappa_h_max": float(kappa_h_max),
        "u_target": float(u_target),
        "seed": int(seed),
        # Bring-up summary-schema parity (latency_* aliases + optional probes NaN).
        "latency_p50": latency_p50,
        "latency_p90": latency_p90,
        "latency_mean": latency_mean,
        "coverage_count": float("nan"),
        "delta_onset_emp": float("nan"),
        "Delta_3": float("nan"),
    }


# ===========================================================================
# Dispatcher entry adapter (interface contract — same as the bring-up scenario).
# ===========================================================================


def simulate_for_dispatcher(row_cfg: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
    """Registry entry: flat `row_cfg` dict → `(traj_df, summary_dict)`.

    Interface contract (the dispatcher calls this): `row_cfg` is a flat dict
    carrying the grid axes `kappa_h_max, u_target, seed` plus the per-run params
    `ticks_per_sec, t_end, dt_ctrl, world, package_name, spawn_depth,
    lead_in_len` and the anchor block
    (`lambda, Sigma_diag/Sigma_u/Sigma_r, K, H, rollout_dt, cost_w…`). Returns
    `(traj_df, summary_dict)` where `traj_df.columns == TRAJ_COLUMNS` (the
    dispatcher appends `engine`/`config_hash`) and `summary_dict` has the summary
    keys (the dispatcher adds engine/config_hash + anchor axes).

    `u_target` is threaded into the AnchorSpec (so the MPPI surge setpoint =
    the grid axis), and into `make_c1_path` for provenance. `t_end` defaults
    to cover one revolution at `u_target`: `(lead_in + 2π/κ) / u + margin`.

    Theory cite: single-simulation contract; join axes shared with the
    reduced-order run.
    """
    kappa_h_max = float(row_cfg["kappa_h_max"])
    u_target = float(row_cfg["u_target"])
    seed = int(row_cfg.get("seed", 42))

    # Anchor: thread the grid u_target into the surge setpoint (override the
    # YAML anchor default so the MPPI tracks at the grid's u, not a fixed 1.5).
    row_for_anchor = dict(row_cfg)
    row_for_anchor["u_target"] = u_target
    anchor = _anchor_from_row(row_for_anchor)

    ticks_per_sec = int(row_cfg.get("ticks_per_sec", 100))
    dt_ctrl = float(row_cfg.get("dt_ctrl", anchor.rollout_dt))
    lead_in_len = float(row_cfg.get("lead_in_len", LEAD_IN_LEN))
    world = str(row_cfg.get("world", WORLD_DEFAULT))
    package_name = str(row_cfg.get("package_name", PACKAGE_DEFAULT))
    spawn_depth = float(row_cfg.get("spawn_depth", 10.0))

    # t_end sizing: cover one revolution (lead-in + circumference) at u_target,
    # with a generous margin. If the YAML gives an explicit t_end, honour it.
    if "t_end" in row_cfg and row_cfg["t_end"] is not None:
        t_end = float(row_cfg["t_end"])
    else:
        if kappa_h_max != 0.0:
            path_len = lead_in_len + 2.0 * np.pi / abs(kappa_h_max)
        else:
            path_len = lead_in_len + 100.0
        u_eff = max(u_target, 0.3)
        t_end = 2.0 * path_len / u_eff  # 2× → margin for transient + below-wall lag

    scenario_cfg = build_torpedo_scenario(
        world=world,
        package_name=package_name,
        ticks_per_sec=ticks_per_sec,
        spawn_depth=spawn_depth,
    )
    return simulate_grid_cell(
        anchor,
        kappa_h_max,
        u_target,
        seed,
        scenario_cfg=scenario_cfg,
        t_end=t_end,
        ticks_per_sec=ticks_per_sec,
        dt_ctrl=dt_ctrl,
        phi_auv=PhiAUV() if (_PHI_AUV_AVAILABLE and PhiAUV is not None) else None,
        lead_in_len=lead_in_len,
    )


# ===========================================================================
# Pure-arithmetic __main__ self-test (no holoocean / no sim execution).
#
# This block self-tests only the deterministic arithmetic that needs no engine:
# the constant-κ path geometry (make_c1_path) + the summary-flag reduction
# (_reduce_summary). It does not call simulate_grid_cell. It imports numpy +
# sim_python.models geometry only.
# ===========================================================================
if __name__ == "__main__":
    print("sim_to_real_grid self-test (pure arithmetic; no holoocean) ...")

    # --- constant-κ path geometry -------------------------------------------
    kappa = 0.10
    u_t = 1.5
    path, total_len = make_c1_path(kappa, u_t, lead_in_len=LEAD_IN_LEN)
    R = 1.0 / kappa
    expect_len = LEAD_IN_LEN + 2.0 * np.pi * R
    assert abs(total_len - expect_len) < 1e-9, f"total_length {total_len} != {expect_len}"

    # Lead-in: κ=0, y=0, ψ=0 along +x for s ∈ [0, lead_in].
    x0, y0, psi0, k0 = path(2.5)
    assert abs(x0 - 2.5) < 1e-9 and abs(y0) < 1e-12, "lead-in position wrong"
    assert abs(psi0) < 1e-12 and abs(k0) < 1e-12, "lead-in κ/ψ not zero"

    # Join point (s = lead_in): on the +x axis, tangent 0, κ jumps to commanded.
    xj, yj, psij, kj = path(LEAD_IN_LEN)
    assert abs(xj - LEAD_IN_LEN) < 1e-9 and abs(yj) < 1e-9, "join not at (lead_in, 0)"
    assert abs(psij) < 1e-12, "join tangent not 0"

    # Quarter lap (ds such that ψ_t = π/2): heading = +90°, point on circle.
    ds_q = (np.pi / 2.0) / kappa
    xq, yq, psiq, kq = path(LEAD_IN_LEN + ds_q)
    assert abs(psiq - np.pi / 2.0) < 1e-9, f"quarter-lap heading {psiq} != π/2"
    assert abs(kq - kappa) < 1e-12, "arc κ != commanded κ"
    # At ψ_t=π/2: x = cx + R, y = cy − sign·R·cos(π/2) = cy = R. (left turn).
    assert abs(xq - (LEAD_IN_LEN + R)) < 1e-6, f"quarter-lap x {xq}"
    assert abs(yq - R) < 1e-6, f"quarter-lap y {yq}"
    # Radius invariant: every arc point is exactly R from the centre (cx, cy).
    for s_test in (LEAD_IN_LEN + 0.3 * total_len, LEAD_IN_LEN + 0.7 * R):
        xs, ys, _, _ = path(s_test)
        rr = np.hypot(xs - LEAD_IN_LEN, ys - R)
        assert abs(rr - R) < 1e-6, f"radius invariant broken at s={s_test}: {rr}"

    # Right turn (κ < 0): mirror — centre at (lead_in, −R), arc dips to −y.
    pathR, _ = make_c1_path(-kappa, u_t)
    _, yqR, psiqR, _ = pathR(LEAD_IN_LEN + ds_q)  # ds_q with κ<0 → ψ_t = −π/2
    assert psiqR < 0.0 and yqR < 0.0, "right turn did not mirror to −y / −ψ"
    print(f"  c1 path  κ={kappa}: R={R:.3f} m, total_len={total_len:.2f} m, "
          f"lead-in straight + arc geometry + radius invariant + L/R sign  OK")

    # --- summary-flag reduction ---------------------------------------------
    # Below-wall tracking cell: small e_perp, status ok → no flags.
    s_ok = _reduce_summary(
        e_perp=np.array([0.02, -0.05, 0.10, 0.03]),
        latency_ms=np.array([4.0, 5.0, 6.0, 4.5]),
        achieved_kappa=np.array([0.099, 0.100, 0.101, 0.100]),
        status="ok", kappa_h_max=0.10, u_target=1.5, seed=42,
    )
    assert s_ok["collision_flag"] is False and s_ok["lost_flag"] is False, "ok-cell flags"
    assert abs(s_ok["sup_e_perp"] - 0.10) < 1e-12, "sup_e_perp wrong"
    assert abs(s_ok["max_achieved_kappa"] - 0.101) < 1e-12, "max κ wrong"
    assert abs(s_ok["mppi_latency_p50"] - np.quantile([4.0, 5.0, 6.0, 4.5], 0.5)) < 1e-9

    # Collision cell: 5 < sup|e_perp| ≤ 10 → collision True, lost False (status ok).
    s_coll = _reduce_summary(
        e_perp=np.array([1.0, -6.5, 4.0]), latency_ms=np.array([5.0]),
        achieved_kappa=np.array([0.14]), status="ok",
        kappa_h_max=0.22, u_target=1.5, seed=43,
    )
    assert s_coll["collision_flag"] is True and s_coll["lost_flag"] is False, "collision-cell"

    # Lost cell: sup|e_perp| > 10 → both flags True; status echoes lost.
    s_lost = _reduce_summary(
        e_perp=np.array([2.0, 11.5]), latency_ms=np.array([5.0]),
        achieved_kappa=np.array([0.14]), status="lost",
        kappa_h_max=0.27, u_target=0.8, seed=44,
    )
    assert s_lost["collision_flag"] is True and s_lost["lost_flag"] is True, "lost-cell"
    assert s_lost["status"] == "lost", "status echo"

    # Stall cell: small e_perp but status='stalled' → lost_flag True.
    s_stall = _reduce_summary(
        e_perp=np.array([0.3, 0.4]), latency_ms=np.array([5.0]),
        achieved_kappa=np.array([0.0]), status="stalled",
        kappa_h_max=0.06, u_target=0.8, seed=45,
    )
    assert s_stall["lost_flag"] is True and s_stall["collision_flag"] is False, "stall-cell"

    # Empty / all-NaN trajectory: NaN sups, lost_flag True (status != ok bail).
    s_empty = _reduce_summary(
        e_perp=np.array([]), latency_ms=np.array([]), achieved_kappa=np.array([]),
        status="nan_state", kappa_h_max=0.18, u_target=1.5, seed=46,
    )
    assert np.isnan(s_empty["sup_e_perp"]) and s_empty["lost_flag"] is True, "empty-cell"
    print("  summary  ok / collision (5<e≤10) / lost (e>10) / stall / empty flags  OK")

    print("sim_to_real_grid self-test PASS (constant-κ path + summary flags; "
          "no holoocean, no sim).")
