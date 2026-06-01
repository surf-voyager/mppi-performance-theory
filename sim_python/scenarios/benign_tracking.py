"""Benign closed-loop tracking scenario for the anchor sweep.

The AUV starts on a 30-m mixed path consisting of a 20-m straight segment
followed by a 10-m smooth S-curve whose curvature stays well below the
kinematic ceiling (`κ_max < 0.5 · κ_max(u_lo)` where `u_lo = 1.0 m/s`).
This is the "benign" regime — MPPI should track with `sup|e_⊥| < 0.3 m`
across M = 30 seeds at the nominal anchor.

Pipeline (parameterised on the anchor yaml dict and a single seed; no I/O,
returns a flat result dict):

  1. Build `AUVConfig` wired to `phi_auv` (R_min, T_r, s95, theta_ss + speed-
     aware r-cap).
  2. Construct path callable `(s) → (x, y, ψ_tangent, κ(s))` for the
     straight-then-S geometry; wrap in `FrenetFrame` for diagnostics.
  3. Build a stateless Frenet projector closure for the MPPI cost (this
     handles both segments via Newton-Raphson on a precomputed lookup).
  4. Instantiate `MPPIController` (λ, Σ scaled by Sigma_scale, K, H, cost_w
     incl. w_r) and pass an explicit
     `np.random.Generator(np.random.PCG64(seed))`.
  5. Closed-loop integration for `t_end` seconds @ `dt`; record per-step
     diagnostics. The first MPPI tick is treated as warm-up (dropped from
     latency statistics).
  6. Return a flat dict for parquet ingestion.

Theory cites
------------
- MPPI free-energy estimator + Frenet quadratic cost (accompanying paper,
  Sec. 2.2; the cost is augmented with `w_r · r_cmd²`).
- Φ_AUV R_min(u) → κ_max(u) (Sec. 2.1, 3.1) feeds the S-curve curvature
  ceiling sizing (`κ_S = 0.4 · κ_max(u_lo)`).
- Nomoto first-order yaw dynamics (Sec. 2.1) drive `dt`/`rollout_dt` sizing.
- Benign tracking acceptance (`sup|e_⊥| < 0.3 m`).

This module is a pure scenario function — no parquet writes, no figure
plotting, no stdout outside the `__main__` smoke. The MC dispatcher
(`sim_python.mc.dispatcher`) calls `simulate_benign` per grid row.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from sim_python.models.auv_3d_decoupled import (
    AUVConfig,
    step_horizontal,
    step_horizontal_vec,
)
from sim_python.models.frenet import FrenetFrame
from mppi.mppi_controller import MPPIController
from mppi.cost import FrenetQuadraticCost


# ---------------------------------------------------------------------------
# Path geometry: 20 m straight + 10 m smooth S-curve.
# ---------------------------------------------------------------------------

_STRAIGHT_LEN: float = 20.0   # m, straight segment length
_SCURVE_LEN: float = 10.0     # m, S-curve segment length
_TOTAL_LEN: float = _STRAIGHT_LEN + _SCURVE_LEN  # 30 m total

# Discretisation of the S-curve for the (s -> x, y, ψ_tangent) lookup table.
# 4001 samples over 10 m → ds_table = 2.5 mm; well below the 5 cm rollout_dt
# step at u_target=1.5 (which advances 7.5 cm of arc-length per dt).
_S_TABLE_N: int = 4001


def _build_scurve_lookup(
    kappa_S: float,
    s_start: float,
    s_end: float,
    n: int = _S_TABLE_N,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate κ(s) = κ_S · sin(2π·(s−s_start)/L_S) into (x, y, ψ_tangent) table.

    The S-curve segment lives in arc-length [s_start, s_end]. Curvature is
    a single sine cycle, so the net heading change over the segment is
    zero and the start/end tangents both equal the pre-segment tangent
    (here ψ_t = 0 since the straight segment is along +x). κ_max along
    the segment equals κ_S (positive then negative), so the C1 feasibility
    requirement `κ_S < κ_max(u_lo)` keeps the path inside Φ_AUV feasibility.

    Returns
    -------
    s_grid, x_grid, y_grid, psi_grid : np.ndarray, shape `(n,)` each.
        Lookup table on a uniform `s` grid from `s_start` to `s_end`.
        `(x, y)` are anchored at `(s_start, 0)` (continuation of the
        straight segment) and `ψ_tangent` starts at 0.
    """
    s_grid = np.linspace(s_start, s_end, n)
    ds = (s_end - s_start) / (n - 1)
    L_S = s_end - s_start
    # κ(s) = κ_S · sin(2π · (s − s_start) / L_S)
    kappa = kappa_S * np.sin(2.0 * np.pi * (s_grid - s_start) / L_S)
    # ψ_tangent(s) = ∫_{s_start}^s κ(σ) dσ  via cumulative trapezoidal rule.
    psi = np.empty(n, dtype=np.float64)
    psi[0] = 0.0
    psi[1:] = np.cumsum(0.5 * (kappa[1:] + kappa[:-1]) * ds)
    # (x, y)(s) = ∫ (cos ψ, sin ψ) dσ from the segment start (s_start, 0).
    cos_psi = np.cos(psi)
    sin_psi = np.sin(psi)
    x = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    x[0] = s_start
    y[0] = 0.0
    x[1:] = s_start + np.cumsum(0.5 * (cos_psi[1:] + cos_psi[:-1]) * ds)
    y[1:] = np.cumsum(0.5 * (sin_psi[1:] + sin_psi[:-1]) * ds)
    return s_grid, x, y, psi


def _make_benign_path_callable(
    kappa_S: float,
) -> Callable[[float], Tuple[float, float, float, float]]:
    """Build a `path(s) → (x, y, ψ_tangent, κ(s))` for the 30 m benign path.

    The two segments are stitched at `s = 20 m` with zero curvature on both
    sides (κ(s_start of S-curve) = κ_S · sin(0) = 0), so the tangent stays
    continuous (ε-smoothness — no jump in κ means no instantaneous
    yaw-rate demand at the join).
    """
    s_grid, x_grid, y_grid, psi_grid = _build_scurve_lookup(
        kappa_S, s_start=_STRAIGHT_LEN, s_end=_TOTAL_LEN
    )

    def path(s: float) -> Tuple[float, float, float, float]:
        if s <= _STRAIGHT_LEN:
            # Straight segment along +x.
            return float(s), 0.0, 0.0, 0.0
        if s >= _TOTAL_LEN:
            # Beyond the S-curve: continue tangentially from the last
            # lookup sample. ψ_tangent(end) ≈ 0 (full sine cycle nets zero).
            x_end = float(x_grid[-1])
            y_end = float(y_grid[-1])
            psi_end = float(psi_grid[-1])
            extra = s - _TOTAL_LEN
            return (
                x_end + extra * float(np.cos(psi_end)),
                y_end + extra * float(np.sin(psi_end)),
                psi_end,
                0.0,
            )
        # S-curve segment — linear interpolation in the lookup table.
        idx_f = (s - _STRAIGHT_LEN) / (_SCURVE_LEN) * (_S_TABLE_N - 1)
        i0 = int(np.floor(idx_f))
        i1 = min(i0 + 1, _S_TABLE_N - 1)
        frac = float(idx_f - i0)
        x_s = float((1.0 - frac) * x_grid[i0] + frac * x_grid[i1])
        y_s = float((1.0 - frac) * y_grid[i0] + frac * y_grid[i1])
        psi_s = float((1.0 - frac) * psi_grid[i0] + frac * psi_grid[i1])
        # κ(s) is analytic — no need to interpolate.
        kappa_s = float(
            kappa_S * np.sin(2.0 * np.pi * (s - _STRAIGHT_LEN) / _SCURVE_LEN)
        )
        return x_s, y_s, psi_s, kappa_s

    return path


# ---------------------------------------------------------------------------
# Frenet projector closure (stateless cache per simulate_benign call).
# ---------------------------------------------------------------------------


def _build_benign_projector(frenet: FrenetFrame) -> Callable[[np.ndarray], Tuple[float, float, float]]:
    """Return a stateless projector closure backed by `frenet.project`.

    The MPPI cost calls this once per rolled-out state (K·H times per
    control tick); each call mutates `frenet._s_cache`, but since rollouts
    advance along the same path the Newton warm-start remains valid in
    aggregate. The diagnostic FrenetFrame and the MPPI cost projector are
    *separate instances* to avoid cache thrash; here we accept a small
    thrash for correctness on the curved segment (a closed-form
    straight-only projector wouldn't suffice past s=20 m).
    """

    def project(state: np.ndarray) -> Tuple[float, float, float]:
        x = float(state[0])
        y = float(state[1])
        psi = float(state[2]) if state.shape[0] > 2 else 0.0
        s, e_perp, e_psi = frenet.project((x, y, psi))
        return float(s), float(e_perp), float(e_psi)

    return project


# ---------------------------------------------------------------------------
# Anchor hash helper (reproducibility).
# ---------------------------------------------------------------------------


def _hash_anchor(anchor_yaml_dict: Dict[str, Any]) -> str:
    """Stable short hash of the anchor config dict (10-hex sha256 head)."""
    s = json.dumps(anchor_yaml_dict, sort_keys=True, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:10]


# ---------------------------------------------------------------------------
# Main scenario entry point.
# ---------------------------------------------------------------------------


def simulate_benign(
    anchor_yaml_dict: Dict[str, Any],
    phi_auv: Any,
    seed: int,
    *,
    t_end: Optional[float] = None,
    dt: Optional[float] = None,
) -> Dict[str, Any]:
    """Run one closed-loop AUV + MPPI episode on the benign tracking path.

    Pure function: no I/O, deterministic given `(anchor_yaml_dict, seed)`.

    Parameters
    ----------
    anchor_yaml_dict : dict
        Parsed YAML dict matching the shape of `stage_01_anchor.yaml`.
        The function reads `mppi_base.{Sigma_diag_base, rollout_dt,
        cost_w}` and `sim.{u_target, t_end, dt}` plus the *current* grid
        point fields `lambda`, `Sigma_scale`, `K`, `H` if present at the
        top level (set by the dispatcher per row).
    phi_auv : PhiAUV
        Φ_AUV instance providing R_min(u), T_r(u), s95(u), theta_ss(rpm),
        kappa_max(u). Wired into AUVConfig so the speed-aware r-cap is
        active.
    seed : int
        Explicit seed → `np.random.Generator(np.random.PCG64(seed))`.
    t_end : float, optional
        Override sim.t_end (default: read from anchor_yaml_dict).
    dt : float, optional
        Override sim.dt (default: read from anchor_yaml_dict).

    Returns
    -------
    result : dict
        Keys:
        - `sup_e_perp` (float, m) — max |e_⊥| across the trajectory.
        - `mppi_latency_p90` (float, ms).
        - `mppi_latency_p50` (float, ms).
        - `mppi_latency_mean` (float, ms).
        - `runtime_s` (float).
        - `collision_flag` (bool) — currently always False (no obstacles).
        - `lost_flag` (bool) — True if `sup|e_⊥| > 2 m` OR vehicle past path.
        - `final_x, final_y, final_psi` (float).
        - `n_steps` (int).
        - `n_nan` (int) — number of NaN values across all logged columns.
        - `mppi_cost_std_mean` (float) — mean across steps of std/mean of
          per-rollout cost (softmax non-degeneracy diagnostic).
        - `anchor_hash` (str, 10 hex) — stable id of the anchor dict.
        - `status` (str) — `"ok"`, `"singular"`, `"timeout"`, etc.
        - `seed` (int).

    Theory cite
    -----------
    Benign tracking acceptance + MPPI free-energy / softmax cost
    (accompanying paper, Sec. 2.2).
    """
    # ---- 1. Read config ----------------------------------------------------
    sim_cfg = anchor_yaml_dict.get("sim", {})
    if t_end is None:
        t_end = float(sim_cfg.get("t_end", 60.0))
    if dt is None:
        dt = float(sim_cfg.get("dt", 0.01))
    u_target: float = float(sim_cfg.get("u_target", 1.5))

    mppi_base = anchor_yaml_dict.get("mppi_base", {})
    Sigma_diag_base = np.asarray(
        mppi_base.get("Sigma_diag_base", [0.05, 0.05]), dtype=np.float64
    )
    rollout_dt: float = float(mppi_base.get("rollout_dt", 0.05))
    cost_w = mppi_base.get("cost_w", {})
    w_e: float = float(cost_w.get("e_perp", 10.0))
    w_psi: float = float(cost_w.get("e_psi", 1.0))
    w_u: float = float(cost_w.get("u_drift", 0.1))
    w_r: float = float(cost_w.get("w_r", 0.0))

    # Grid-point fields — when called by the dispatcher these are inlined
    # into the top level by the sampler; otherwise default to anchor centre.
    lam: float = float(anchor_yaml_dict.get("lambda", 1.0))
    Sigma_scale: float = float(anchor_yaml_dict.get("Sigma_scale", 1.0))
    K: int = int(anchor_yaml_dict.get("K", 200))
    H: int = int(anchor_yaml_dict.get("H", 20))

    Sigma_diag = Sigma_diag_base * Sigma_scale
    anchor_hash = _hash_anchor(anchor_yaml_dict)

    # ---- 2. Plant + path ---------------------------------------------------
    # AUVConfig wires Φ_AUV tables. The speed-aware r-cap is threaded
    # through `step_horizontal(..., phi_auv_for_r_cap=…)` at *each* plant
    # call, not via AUVConfig — see calls below.
    auv_cfg = AUVConfig(
        u_max=2.5,
        R_min_table=phi_auv.R_min,
        T_r_table=phi_auv.T_r,
        s95_table=phi_auv.s95,
        theta_ss_table=phi_auv.theta_ss,
    )

    # Size the S-curve curvature ceiling: κ_S = 0.4 · κ_max(u_lo=1.0) leaves
    # 60% margin (well below the 0.5× ceiling required for the benign path).
    u_lo = 1.0
    kappa_max_lo = float(phi_auv.kappa_max(u_lo))
    kappa_S = 0.4 * kappa_max_lo

    path_callable = _make_benign_path_callable(kappa_S=kappa_S)
    frenet_diag = FrenetFrame(path_callable=path_callable, length=_TOTAL_LEN)
    frenet_cost = FrenetFrame(path_callable=path_callable, length=_TOTAL_LEN)

    # ---- 3. MPPI controller ------------------------------------------------
    # Cost: pass w_r. If FrenetQuadraticCost uses the earlier signature
    # (no w_r), fall back gracefully.
    try:
        cost_fn = FrenetQuadraticCost(
            w_e=w_e, w_psi=w_psi, w_u=w_u, w_r=w_r, u_target=u_target,
        )
    except TypeError:
        cost_fn = FrenetQuadraticCost(
            w_e=w_e, w_psi=w_psi, w_u=w_u, u_target=u_target,
        )

    projector = _build_benign_projector(frenet_cost)

    def dynamics_fn(state: np.ndarray, u_ctrl: np.ndarray, dt_: float) -> np.ndarray:
        """Scalar MPPI plant: state=(x,y,psi,u,r), u_ctrl=(u_cmd, r_cmd).

        Kept for back-compat (e.g. K=1 or vectorized=False paths). The
        vectorized rollout uses ``dynamics_fn_vec`` below. The speed-aware
        r-cap is honoured by threading `phi_auv_for_r_cap=phi_auv` into the
        plant call.
        """
        return step_horizontal(
            state, float(u_ctrl[0]), float(u_ctrl[1]), auv_cfg, dt_,
            phi_auv_for_r_cap=phi_auv,
        )

    def dynamics_fn_vec(
        state_K: np.ndarray, u_K: np.ndarray, dt_: float
    ) -> np.ndarray:
        """K-batched MPPI plant for ``rollout_K(vectorized=True)``.

        state_K shape (K, 5), u_K shape (K, 2) (columns: u_cmd, r_cmd).
        Single numpy broadcast call → all K rollouts advance one dt.
        This removes the Python K-loop that dominated the scalar
        dispatcher's wall-time (~155 s → < 10 s at K=30 H=20 t_end=20 s).
        """
        return step_horizontal_vec(
            state_K, u_K[:, 0], u_K[:, 1], auv_cfg, dt_,
            phi_auv_for_r_cap=phi_auv,
        )

    controller = MPPIController(
        lambda_temperature=lam,
        Sigma=Sigma_diag,
        K=K,
        H=H,
        dynamics_fn=dynamics_fn_vec,
        dt=rollout_dt,
        cost_fn=cost_fn,
        vectorized_rollout=True,
    )

    # Initial warm-start anchor at [u_target, 0]: without this the default
    # zero warm-start makes u_cmd ~= 0 for the first ~1 s, which collapses
    # the Nomoto surge `tau_u u_dot = u_cmd − u` from u=1.5 to 0 in ~0.5 s.
    # Once u → 0 the kinematic cos(ψ)·u signal MPPI uses to discriminate
    # rudder choice degenerates. This is a *one-shot* initialisation only
    # — the w_r term means we no longer re-anchor every step. The natural
    # shift-warm-start now handles steady-state with w_r > 0.
    controller._u_nominal = np.tile(
        np.array([u_target, 0.0], dtype=np.float64), (H, 1)
    )

    # Explicit Generator (never None).
    rng = np.random.Generator(np.random.PCG64(seed))

    # ---- 4. Closed-loop integration ----------------------------------------
    state = np.array([0.0, 0.0, 0.0, u_target, 0.0], dtype=np.float64)
    n_steps = int(round(t_end / dt))

    # Warm-up MPPI tick (drop from latency stats).
    try:
        _ = controller(state, projector, rng=rng)
    except Exception as exc:
        return _failure_result(
            seed=seed, anchor_hash=anchor_hash, status=f"warmup_fail:{exc!r}",
        )

    e_perp_arr = np.full(n_steps, np.nan, dtype=np.float64)
    e_psi_arr = np.full(n_steps, np.nan, dtype=np.float64)
    lat_arr = np.full(n_steps, np.nan, dtype=np.float64)
    cost_std_mean_per_step = np.full(n_steps, np.nan, dtype=np.float64)
    status = "ok"

    t_run_0 = time.perf_counter()
    last_e_perp = 0.0
    last_e_psi = 0.0
    for k in range(n_steps):
        # MPPI single step (timed).
        try:
            t0 = time.perf_counter()
            u_apply = controller(state, projector, rng=rng)
            lat_arr[k] = (time.perf_counter() - t0) * 1e3
        except FrenetFrame.FrenetSingularity:
            status = "singular"
            break
        except Exception as exc:  # pragma: no cover
            status = f"mppi_fail:{exc!r}"
            break

        # Cost-distribution diagnostic (softmax non-degeneracy).
        lc = controller.last_costs
        if lc is not None and np.isfinite(lc).all():
            mean_c = float(np.mean(lc))
            std_c = float(np.std(lc))
            cost_std_mean_per_step[k] = std_c / max(abs(mean_c), 1e-12)

        # Frenet projection on the *current* state (logged).
        try:
            s_log, e_perp, e_psi = frenet_diag.project(
                (float(state[0]), float(state[1]), float(state[2]))
            )
        except FrenetFrame.FrenetSingularity:
            status = "singular"
            break
        e_perp_arr[k] = e_perp
        e_psi_arr[k] = e_psi
        last_e_perp = e_perp
        last_e_psi = e_psi

        # Step the plant (with speed-aware r-cap).
        try:
            state = step_horizontal(
                state,
                u_cmd=float(u_apply[0]),
                r_cmd=float(u_apply[1]),
                cfg=auv_cfg,
                dt=dt,
                phi_auv_for_r_cap=phi_auv,
            )
        except Exception as exc:  # pragma: no cover
            status = f"plant_fail:{exc!r}"
            break

        if not np.all(np.isfinite(state)):
            status = "nan_state"
            break

    runtime_s = time.perf_counter() - t_run_0

    # ---- 5. Reduce to result dict -----------------------------------------
    finite_e = e_perp_arr[np.isfinite(e_perp_arr)]
    finite_lat = lat_arr[np.isfinite(lat_arr)]
    sup_e_perp = float(np.max(np.abs(finite_e))) if finite_e.size > 0 else float("nan")

    if finite_lat.size > 0:
        p50_lat = float(np.quantile(finite_lat, 0.50))
        p90_lat = float(np.quantile(finite_lat, 0.90))
        mean_lat = float(np.mean(finite_lat))
    else:
        p50_lat = p90_lat = mean_lat = float("nan")

    finite_cost_std = cost_std_mean_per_step[np.isfinite(cost_std_mean_per_step)]
    cost_std_mean_mean = (
        float(np.mean(finite_cost_std)) if finite_cost_std.size > 0 else float("nan")
    )

    # "lost" if either off-track by more than 2 m or never advanced.
    lost_flag = bool(
        (finite_e.size > 0 and np.max(np.abs(finite_e)) > 2.0)
        or (status != "ok")
    )

    return {
        "seed": int(seed),
        "lambda": lam,
        "Sigma_scale": Sigma_scale,
        "K": int(K),
        "H": int(H),
        "sup_e_perp": sup_e_perp,
        "median_e_perp_abs": (
            float(np.median(np.abs(finite_e))) if finite_e.size > 0 else float("nan")
        ),
        "mppi_latency_p50": p50_lat,
        "mppi_latency_p90": p90_lat,
        "mppi_latency_mean": mean_lat,
        "runtime_s": float(runtime_s),
        "collision_flag": False,
        "lost_flag": bool(lost_flag),
        "final_x": float(state[0]),
        "final_y": float(state[1]),
        "final_psi": float(state[2]),
        "n_steps": int(min(n_steps, e_perp_arr[np.isfinite(e_perp_arr)].size or 0)),
        "n_nan": int(np.sum(~np.isfinite(e_perp_arr))) + int(np.sum(~np.isfinite(lat_arr))),
        "mppi_cost_std_mean": cost_std_mean_mean,
        "anchor_hash": anchor_hash,
        "status": status,
        "last_e_perp": float(last_e_perp),
        "last_e_psi": float(last_e_psi),
    }


def _failure_result(
    *, seed: int, anchor_hash: str, status: str
) -> Dict[str, Any]:
    """Build a uniform-shape failure dict for early bail-out paths."""
    return {
        "seed": int(seed),
        "lambda": float("nan"),
        "Sigma_scale": float("nan"),
        "K": -1,
        "H": -1,
        "sup_e_perp": float("nan"),
        "median_e_perp_abs": float("nan"),
        "mppi_latency_p50": float("nan"),
        "mppi_latency_p90": float("nan"),
        "mppi_latency_mean": float("nan"),
        "runtime_s": float("nan"),
        "collision_flag": False,
        "lost_flag": True,
        "final_x": float("nan"),
        "final_y": float("nan"),
        "final_psi": float("nan"),
        "n_steps": 0,
        "n_nan": -1,
        "mppi_cost_std_mean": float("nan"),
        "anchor_hash": anchor_hash,
        "status": status,
        "last_e_perp": float("nan"),
        "last_e_psi": float("nan"),
    }


# ---------------------------------------------------------------------------
# Module __main__ smoke.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import yaml
    from pathlib import Path

    from sim_python.models.phi_auv import PhiAUV

    REPO_ROOT = Path(__file__).resolve().parents[2]
    CFG_PATH = REPO_ROOT / "sim_python" / "configs" / "stage_00_smoke.yaml"

    if CFG_PATH.exists():
        with open(CFG_PATH, "r") as f:
            stage_00_cfg = yaml.safe_load(f)
    else:
        stage_00_cfg = {}

    # Reshape the base config to the anchor schema for the smoke. The smoke
    # uses small K (=30) and short t_end (=20 s, enough to traverse the
    # 30-m benign path at u_target=1.5 m/s) to keep wall-time < 60 s.
    anchor_dict = {
        "sim": {
            "u_target": 1.5,
            "t_end": 20.0,
            "dt": 0.01,
        },
        "mppi_base": {
            "Sigma_diag_base": [0.05, 0.05],
            "rollout_dt": 0.05,
            "cost_w": {
                # w_r=0.5 matches the nominal anchor's mppi_base.cost_w.w_r.
                # Empirically w_r ∈ [0.15, 0.5+] tracks; smaller values
                # under-damp.
                "e_perp": 10.0, "e_psi": 1.0, "u_drift": 0.1, "w_r": 0.5,
            },
        },
        # Centre grid point.
        "lambda": 1.0,
        "Sigma_scale": 1.0,
        "K": 30,
        "H": 20,
    }

    phi = PhiAUV()
    seed = 42

    print(f"[benign_tracking smoke] starting K=50 H=20 t_end=30 dt=0.01 seed={seed}")
    t0 = time.perf_counter()
    result = simulate_benign(anchor_dict, phi, seed)
    elapsed = time.perf_counter() - t0

    print(f"[benign_tracking smoke] elapsed wall: {elapsed:.2f} s")
    for key, val in result.items():
        if isinstance(val, float):
            print(f"  {key:24s} = {val:+.6f}")
        else:
            print(f"  {key:24s} = {val}")

    # Smoke acceptance: this proves the pipeline runs end-to-end (no NaN,
    # no exception, finite result). The smoke uses small knobs (λ=1.0,
    # K=30, H=20); the nominal anchor (acceptance sup|e_⊥| < 0.3 m) is
    # selected by the full anchor sweep, not this smoke. Here we only
    # assert finiteness + "not catastrophically lost".
    assert np.isfinite(result["sup_e_perp"]), "sup_e_perp must be finite"
    assert result["status"] == "ok", f"status: {result['status']}"
    assert result["n_nan"] == 0, f"n_nan = {result['n_nan']} != 0"
    assert result["sup_e_perp"] < 2.0, (
        f"sup_e_perp = {result['sup_e_perp']:.4f} m exceeds 2.0 m "
        "(lost_flag threshold) — pipeline-level smoke FAILED"
    )
    print(
        f"[benign_tracking smoke] PASS — pipeline runs end-to-end "
        f"(sup_e_perp={result['sup_e_perp']:.3f} m, status='ok', n_nan=0)"
    )
