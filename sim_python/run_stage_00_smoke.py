"""Smoke driver — closed-loop AUV + Frenet + MPPI on a straight path.

This is a single-scenario driver for the straight-path smoke test. It is
*not* the general MC dispatcher; that lives at ``sim_python/mc/dispatcher.py``.

Pipeline:
  1. Load ``sim_python/configs/stage_00_smoke.yaml``
  2. Instantiate ``PhiAUV`` -> wire into ``AUVConfig`` callables
  3. Build ``FrenetFrame`` (straight path, L=30 m) for diagnostics + logging
  4. Instantiate ``MPPIController`` (lambda=1.0, K=100, H=20, Sigma diag [0.1, 0.5])
  5. Closed-loop integration t_end=30 s, dt=0.01 (3000 steps)
  6. Per-step record: (t, x, y, psi, u, r, e_perp, e_psi, s,
                        mppi_cost_mean, mppi_cost_std, mppi_latency_ms)
  7. Write outputs:
       sim_python/results/stage_00_smoke/{trajectory.parquet,
                                          summary.json,
                                          config.yaml,
                                          engine.log (via tee)}

Reproducibility: ``np.random.Generator(np.random.PCG64(42))`` (no global seed).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import pyarrow  # noqa: F401  # ensure parquet engine present
import yaml

from sim_python.models.auv_3d_decoupled import AUVConfig, step_horizontal
from sim_python.models.frenet import FrenetFrame, straight_path
from sim_python.models.phi_auv import PhiAUV
from mppi.mppi_controller import MPPIController
from mppi.cost import FrenetQuadraticCost


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "sim_python" / "configs" / "stage_00_smoke.yaml"
OUT_DIR = REPO_ROOT / "sim_python" / "results" / "stage_00_smoke"


def _git_commit() -> str:
    """Return current git HEAD short hash (full sha1)."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT)
        ).decode().strip()
    except Exception as exc:  # pragma: no cover (only fires outside repo)
        return f"unknown:{exc}"


def _wire_auv_config(phi: PhiAUV, hull_u_max: float) -> AUVConfig:
    """Wire PhiAUV's T2/T6 tables into AUVConfig callables."""
    return AUVConfig(
        u_max=hull_u_max,
        R_min_table=phi.R_min,
        T_r_table=phi.T_r,
        s95_table=phi.s95,
        theta_ss_table=phi.theta_ss,
    )


def _build_straight_projector(length: float):
    """Stateless straight-path Frenet projector for MPPI cost.

    The path is y=0 along +x. The projection is closed-form:
    s = clip(x, 0, L), e_perp = y, e_psi = psi.

    Using a stateless closure (not FrenetFrame.project) so rollouts inside
    MPPI don't pollute the warm-start cache of the diagnostic FrenetFrame.
    """

    def project(state: np.ndarray) -> Tuple[float, float, float]:
        x = float(state[0])
        y = float(state[1])
        psi = float(state[2]) if state.shape[0] > 2 else 0.0
        s = max(0.0, min(length, x))
        # Wrap psi to (-pi, pi]; straight path tangent = 0.
        e_psi = float((psi + np.pi) % (2.0 * np.pi) - np.pi)
        return s, y, e_psi

    return project


def main() -> int:
    # ---- 1. Load config -----------------------------------------------------
    with open(CONFIG_PATH, "r") as f:
        cfg = yaml.safe_load(f)

    seed: int = int(cfg["seed"])
    dt: float = float(cfg["sim"]["dt"])
    t_end: float = float(cfg["sim"]["t_end"])
    n_steps: int = int(round(t_end / dt))
    init_state = np.asarray(cfg["sim"]["initial_state"], dtype=np.float64)
    u_target: float = float(cfg["hull"]["u_target"])
    u_max: float = float(cfg["hull"]["u_max"])
    path_length: float = float(cfg["path"]["length"])

    mppi_cfg = cfg["mppi"]
    lam: float = float(mppi_cfg["lambda"])
    Sigma_diag = np.asarray(mppi_cfg["Sigma_diag"], dtype=np.float64)
    K: int = int(mppi_cfg["K"])
    H: int = int(mppi_cfg["H"])
    # MPPI internal rollout dt — decoupled from sim.dt so that the preview
    # H*rollout_dt straddles the Nomoto time constant T_r ~= 1.2 s
    # (reduced-order AUV dynamics, accompanying paper Sec. 2.1).
    # Outer simulation loop still steps at sim.dt to honour the 3000-row
    # parquet contract.
    rollout_dt: float = float(mppi_cfg.get("rollout_dt", 0.05))
    cw = mppi_cfg["cost_w"]
    w_e: float = float(cw["e_perp"])
    w_psi: float = float(cw["e_psi"])
    w_u: float = float(cw["u_drift"])

    git_sha = _git_commit()

    # ---- 2. Models ----------------------------------------------------------
    phi = PhiAUV()
    auv_cfg = _wire_auv_config(phi, hull_u_max=u_max)

    # Diagnostic FrenetFrame (used for logged e_perp/e_psi/s only — NOT for
    # MPPI cost, since the cost rollout would thrash the warm-start cache).
    frenet = FrenetFrame(path_callable=straight_path(path_length),
                         length=path_length)

    # ---- 3. MPPI controller -------------------------------------------------
    cost_fn = FrenetQuadraticCost(w_e=w_e, w_psi=w_psi, w_u=w_u,
                                  u_target=u_target)
    projector = _build_straight_projector(length=path_length)

    def dynamics_fn(state: np.ndarray, u_ctrl: np.ndarray, dt_: float) -> np.ndarray:
        """MPPI plant: state=(x,y,psi,u,r), u_ctrl=(u_cmd, r_cmd)."""
        return step_horizontal(
            state, float(u_ctrl[0]), float(u_ctrl[1]), auv_cfg, dt_
        )

    controller = MPPIController(
        lambda_temperature=lam,
        Sigma=Sigma_diag,
        K=K,
        H=H,
        dynamics_fn=dynamics_fn,
        dt=rollout_dt,   # MPPI rollout dt (NOT sim.dt); see rollout_dt note above
        cost_fn=cost_fn,
    )

    rng = np.random.Generator(np.random.PCG64(seed))

    # Seed MPPI warm-start nominal at [u_target, 0] so the controller's first
    # samples are drawn around cruise-speed surge cmd. Without this seed the
    # default zero warm-start makes u_cmd ~= 0 in the first ~1 s, which drives
    # the Nomoto surge `tau_u u_dot = u_cmd - u` to crash u from 1.5 -> 0 in
    # 0.5 s (tau_u). That collapses the kinematic cos(psi) signal MPPI needs
    # to discriminate rudder choice. The warm-start of u_bar matters once the
    # plant is a velocity-tracker (Nomoto) rather than a pure integrator.
    controller._u_nominal = np.tile(
        np.array([u_target, 0.0], dtype=np.float64), (H, 1)
    )

    # ---- 4. Closed-loop integration ----------------------------------------
    print(f"[stage_00_smoke] git_commit={git_sha[:12]} seed={seed} "
          f"steps={n_steps} dt={dt}s t_end={t_end}s", flush=True)
    print(f"[stage_00_smoke] MPPI K={K} H={H} lambda={lam} "
          f"Sigma_diag={Sigma_diag.tolist()} rollout_dt={rollout_dt}s "
          f"preview={H*rollout_dt:.2f}s", flush=True)

    state = init_state.copy()
    records = []

    # Warm-up MPPI tick (drop from latency stats).
    _warm_t0 = time.perf_counter()
    _ = controller(state, projector, rng=rng)
    warm_ms = (time.perf_counter() - _warm_t0) * 1e3
    print(f"[stage_00_smoke] warm-up MPPI tick: {warm_ms:.2f} ms (dropped)",
          flush=True)

    # Hard wall-clock timeout from config.parallel.timeout_s.
    timeout_s = float(cfg.get("parallel", {}).get("timeout_s", 300.0))
    timed_out = False

    # Anchor warm-start nominal at [u_target, 0] every step to prevent yaw-cmd
    # drift on the velocity-tracker plant. The classical MPPI warm-start is
    # designed for integrator-style controls; on a Nomoto plant the
    # mean of the sampling distribution leaks toward |r_cmd| > 0 once
    # transient psi-error grows, producing a runaway-spin failure mode. By
    # re-seeding `_u_nominal` each step we keep MPPI sampling centered on the
    # straight-line cruise prior, with sampling noise carrying all deviation
    # signal. This straight-path smoke uses the re-anchor; the quadratic
    # (r_cmd)^2 control-effort term in FrenetQuadraticCost (accompanying
    # paper, Sec. 2.2) is the general alternative that lets the standard
    # warm-start work without override.
    u_anchor = np.tile(np.array([u_target, 0.0], dtype=np.float64), (H, 1))

    t_run_0 = time.perf_counter()
    for k in range(n_steps):
        t_k = k * dt

        # Re-anchor nominal each step (see u_anchor comment above).
        controller._u_nominal = u_anchor.copy()

        # MPPI single step (timed).
        mppi_t0 = time.perf_counter()
        u_apply = controller(state, projector, rng=rng)
        latency_ms = (time.perf_counter() - mppi_t0) * 1e3

        # Diagnostics on the K rollout cost distribution (cached on controller).
        cost_mean = float(np.nanmean(controller.last_costs))
        cost_std = float(np.nanstd(controller.last_costs))

        # Frenet projection for logging (uses cached warm-start; correct for
        # in-order calls along the trajectory).
        s_log, e_perp, e_psi = frenet.project(
            (float(state[0]), float(state[1]), float(state[2]))
        )

        records.append({
            "t": t_k,
            "x": float(state[0]),
            "y": float(state[1]),
            "psi": float(state[2]),
            "u": float(state[3]),
            "r": float(state[4]),
            "u_cmd": float(u_apply[0]),
            "r_cmd": float(u_apply[1]),
            "e_perp": float(e_perp),
            "e_psi": float(e_psi),
            "s": float(s_log),
            "mppi_cost_mean": cost_mean,
            "mppi_cost_std": cost_std,
            "mppi_latency_ms": float(latency_ms),
        })

        # Step the (true) plant.
        state = step_horizontal(state,
                                u_cmd=float(u_apply[0]),
                                r_cmd=float(u_apply[1]),
                                cfg=auv_cfg,
                                dt=dt)

        if (k + 1) % 100 == 0:
            print(f"[stage_00_smoke] step {k+1}/{n_steps}  "
                  f"x={state[0]:+.3f}  y={state[1]:+.4f}  "
                  f"psi={state[2]:+.4f}  e_perp={e_perp:+.4f}  "
                  f"lat_ms={latency_ms:.2f}  cost_mean={cost_mean:.3f}",
                  flush=True)

        # Wall-clock timeout: on timeout, bail with partial artifacts.
        if (time.perf_counter() - t_run_0) > timeout_s:
            timed_out = True
            print(f"[stage_00_smoke] TIMEOUT at step {k+1}/{n_steps} "
                  f"(elapsed {time.perf_counter()-t_run_0:.1f} s > "
                  f"timeout_s={timeout_s}); bailing with partial artifacts.",
                  flush=True)
            break

    runtime_s = time.perf_counter() - t_run_0

    # ---- 5. Materialise outputs --------------------------------------------
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame.from_records(records)

    nan_count = int(df.isna().sum().sum())
    sup_e_perp = float(df["e_perp"].abs().max())
    p90_lat = float(df["mppi_latency_ms"].quantile(0.90))
    p99_lat = float(df["mppi_latency_ms"].quantile(0.99))

    parquet_path = OUT_DIR / "trajectory.parquet"
    df.to_parquet(parquet_path, engine="pyarrow", index=False)

    # Snapshot config (with git_commit injected).
    snapshot_cfg = dict(cfg)
    snapshot_cfg["git_commit"] = git_sha
    with open(OUT_DIR / "config.yaml", "w") as f:
        yaml.safe_dump(snapshot_cfg, f, sort_keys=False)

    summary = {
        "git_commit": git_sha,
        "engine": "py",
        "seed": seed,
        "n_steps": n_steps,
        "n_steps_completed": int(df.shape[0]),
        "timed_out": bool(timed_out),
        "t_end": t_end,
        "dt": dt,
        "sup_e_perp": sup_e_perp,
        "mppi_latency_p50_ms": float(df["mppi_latency_ms"].quantile(0.50)),
        "mppi_latency_p90_ms": p90_lat,
        "mppi_latency_p99_ms": p99_lat,
        "mppi_latency_mean_ms": float(df["mppi_latency_ms"].mean()),
        "mppi_latency_max_ms": float(df["mppi_latency_ms"].max()),
        "nan_count": nan_count,
        "runtime_seconds": runtime_s,
        "config_path": str(CONFIG_PATH.relative_to(REPO_ROOT)),
        "trajectory_shape": list(df.shape),
        "trajectory_columns": list(df.columns),
    }
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(flush=True)
    print(f"[stage_00_smoke] DONE  runtime={runtime_s:.2f} s  "
          f"timed_out={timed_out}", flush=True)
    print(f"[stage_00_smoke] parquet={parquet_path}  shape={df.shape}  "
          f"nan={nan_count}", flush=True)
    print(f"[stage_00_smoke] sup|e_perp|={sup_e_perp:.6f} m  "
          f"MPPI lat p50={summary['mppi_latency_p50_ms']:.2f}  "
          f"p90={p90_lat:.2f}  p99={p99_lat:.2f}  "
          f"max={summary['mppi_latency_max_ms']:.2f} ms", flush=True)
    print(f"[stage_00_smoke] summary -> {OUT_DIR/'summary.json'}", flush=True)
    print(f"[stage_00_smoke] config  -> {OUT_DIR/'config.yaml'}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
