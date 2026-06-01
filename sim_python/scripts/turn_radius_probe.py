"""Turn-radius probe.

Verifies the Phi_AUV anchor ``R_min(1.5) ~= 7.20 m`` empirically through the
AUV plant by:

  1. Running 30 s straight at u=1.5 m/s to reach surge steady state.
  2. Issuing the *kinematically consistent* max yaw-rate command
     ``r_cmd = kappa_max(1.5) * u_target`` (i.e. the largest r that
     respects R_min at this speed) and integrating for 30 s
     (~1.5 revolutions at r ~ 0.21 rad/s).
  3. Recording (x, y) for the turning segment.
  4. Least-squares circle fit (Kasa method):
        (x - x_c)^2 + (y - y_c)^2 = R^2
     re-cast as a linear system over (a, b, c) with
        x^2 + y^2 = 2*a*x + 2*b*y + c,   R = sqrt(a^2 + b^2 + c).
  5. Compare R_fit against ``phi.R_min(1.5)`` (acceptance: rel-err < 5%).

Also writes a control probe at r_cmd = AUVConfig.r_max (saturated yaw-rate)
as a *diagnostic* — this returns ``R = u_target / r_max`` rather than R_min,
since the model's r-cap is the global max (RPM=1500). Reporting both
makes the distinction between "kinematic R_min" and "yaw-rate-cap R"
transparent.

Outputs:
  - sim_python/results/stage_00_smoke/turn_radius_probe.csv
      columns: t, x, y, psi, u, r, r_cmd
  - sim_python/results/stage_00_smoke/figures/fig_00_turn_radius_fit.{png,pdf}

Run:
  PYTHONPATH=. python sim_python/scripts/turn_radius_probe.py

Theory cites:
  - Accompanying paper, Sec. 3.1 — R_min(u_900) = 7.20 m anchor
  - Accompanying paper, Sec. 3.2 — Nomoto first-order tau_r * r_dot = K_r * delta - r
  - acceptance |R_fit - R_min(1.5)| / R_min < 5%
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sim_python.models.phi_auv import PhiAUV
from sim_python.models.auv_3d_decoupled import AUVConfig, step_horizontal


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "sim_python" / "results" / "stage_00_smoke"
FIG_DIR = OUT_DIR / "figures"


def _git_short() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT)
        ).decode().strip()
    except Exception:
        return "unknown"


def _wire_cfg(phi: PhiAUV) -> AUVConfig:
    return AUVConfig(
        R_min_table=phi.R_min,
        T_r_table=phi.T_r,
        s95_table=phi.s95,
        theta_ss_table=phi.theta_ss,
    )


def _kasa_circle_fit(x: np.ndarray, y: np.ndarray):
    """Kasa least-squares circle fit.

    Solve (x - xc)^2 + (y - yc)^2 = R^2 via the linear form
        2*xc*x + 2*yc*y + (R^2 - xc^2 - yc^2) = x^2 + y^2
    over unknowns (a, b, c) = (xc, yc, R^2 - xc^2 - yc^2).
    """
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    xc, yc, c = float(sol[0]), float(sol[1]), float(sol[2])
    R = float(np.sqrt(c + xc * xc + yc * yc))
    return xc, yc, R


def _run_segment(cfg: AUVConfig, state0: np.ndarray, r_cmd: float,
                 u_cmd: float, dt: float, t_seg: float) -> pd.DataFrame:
    n = int(round(t_seg / dt))
    rec = []
    state = state0.copy()
    for k in range(n):
        rec.append({
            "t": k * dt,
            "x": float(state[0]),
            "y": float(state[1]),
            "psi": float(state[2]),
            "u": float(state[3]),
            "r": float(state[4]),
            "r_cmd": float(r_cmd),
        })
        state = step_horizontal(state, u_cmd=u_cmd, r_cmd=r_cmd, cfg=cfg, dt=dt)
    return pd.DataFrame.from_records(rec)


def main() -> int:
    phi = PhiAUV()
    cfg = _wire_cfg(phi)

    u_target = 1.5
    dt = 0.01
    R_min_15 = phi.R_min(u_target)
    kappa_max_15 = phi.kappa_max(u_target)
    r_kinematic = kappa_max_15 * u_target  # max r consistent with R_min(u)
    r_saturated = cfg.r_max                # AUVConfig global yaw-rate cap

    # 1. Pre-roll 30 s straight to reach surge steady state.
    pre = _run_segment(
        cfg,
        state0=np.array([0.0, 0.0, 0.0, u_target, 0.0]),
        r_cmd=0.0, u_cmd=u_target, dt=dt, t_seg=30.0,
    )
    state_ss = np.array([
        pre["x"].iloc[-1], pre["y"].iloc[-1], pre["psi"].iloc[-1],
        pre["u"].iloc[-1], pre["r"].iloc[-1],
    ])

    # 2. Turning segment at r_cmd = kinematic max (R_min anchor test).
    turn = _run_segment(
        cfg, state0=state_ss, r_cmd=r_kinematic, u_cmd=u_target,
        dt=dt, t_seg=60.0,
    )

    # 3. Control diagnostic: r_cmd = AUVConfig.r_max (saturated).
    turn_sat = _run_segment(
        cfg, state0=state_ss, r_cmd=r_saturated, u_cmd=u_target,
        dt=dt, t_seg=60.0,
    )

    # 4. Use last ~80% of each turn (skip transient) for circle fit.
    n_skip = int(0.20 * len(turn))
    xk, yk = turn["x"].values[n_skip:], turn["y"].values[n_skip:]
    xc_k, yc_k, R_fit_k = _kasa_circle_fit(xk, yk)
    err_kinematic = (R_fit_k - R_min_15) / R_min_15

    xs, ys = turn_sat["x"].values[n_skip:], turn_sat["y"].values[n_skip:]
    xc_s, yc_s, R_fit_s = _kasa_circle_fit(xs, ys)

    print(f"[turn_probe] R_min(1.5)         = {R_min_15:.4f} m  (Phi_AUV / T2)")
    print(f"[turn_probe] kappa_max(1.5)     = {kappa_max_15:.4f} rad/m")
    print(f"[turn_probe] r_kinematic        = {r_kinematic:.4f} rad/s")
    print(f"[turn_probe] r_saturated (r_max)= {r_saturated:.4f} rad/s")
    print(f"[turn_probe] R_fit @ r_kinematic= {R_fit_k:.4f} m  "
          f"(Delta={100.0*err_kinematic:+.2f}%)")
    print(f"[turn_probe] R_fit @ r_saturated= {R_fit_s:.4f} m  "
          f"(model u/r = {u_target/r_saturated:.4f} m)")

    # 5. Save trajectory CSV.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_df = turn.copy()
    out_df["segment"] = "kinematic"
    out_sat = turn_sat.copy()
    out_sat["segment"] = "saturated"
    pd.concat([out_df, out_sat], ignore_index=True).to_csv(
        OUT_DIR / "turn_radius_probe.csv", index=False,
    )

    # 6. Figure: x-y trajectories + fitted circles + R_min reference.
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    git_hash = _git_short()

    fig, ax = plt.subplots(figsize=(6.5, 6.5))

    # Empirical kinematic-r turn.
    ax.plot(turn["x"], turn["y"], color="C0", lw=1.2,
            label=f"AUV traj @ r_cmd={r_kinematic:.3f} rad/s "
                  f"(kinematic max)")
    # Fitted circle (kinematic).
    theta = np.linspace(0, 2*np.pi, 400)
    ax.plot(xc_k + R_fit_k * np.cos(theta),
            yc_k + R_fit_k * np.sin(theta),
            color="C0", ls="--", lw=1.0,
            label=f"Kasa fit: R={R_fit_k:.3f} m")
    # R_min reference circle, anchored at fitted center.
    ax.plot(xc_k + R_min_15 * np.cos(theta),
            yc_k + R_min_15 * np.sin(theta),
            color="k", ls=":", lw=1.2,
            label=f"R_min(1.5) ref = {R_min_15:.3f} m (Phi_AUV)")
    # Saturated diagnostic (in light gray, secondary).
    ax.plot(turn_sat["x"], turn_sat["y"], color="C3", lw=0.8, alpha=0.55,
            label=f"diag: r_cmd=r_max={r_saturated:.3f} "
                  f"-> R={R_fit_s:.3f} m")

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Turn radius cross-check vs Phi_AUV R_min(1.5)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    caption = (f"config_hash={git_hash} seed=42  |Delta|="
               f"{100.0*abs(err_kinematic):.2f}% vs 5% tol")
    fig.text(0.02, 0.005, caption, fontsize=7, family="monospace")
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(FIG_DIR / "fig_00_turn_radius_fit.png", dpi=150)
    fig.savefig(FIG_DIR / "fig_00_turn_radius_fit.pdf", format="pdf")
    plt.close(fig)

    # Return non-zero on acceptance failure so caller can catch.
    if abs(err_kinematic) >= 0.05:
        print(f"[turn_probe] FAIL: |Delta|={100*abs(err_kinematic):.2f}% "
              f">= 5% tolerance")
        return 1
    print(f"[turn_probe] PASS: |Delta|={100*abs(err_kinematic):.2f}% < 5%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
