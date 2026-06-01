"""Write key_metrics.csv (one-row summary of summary.json +
derived metrics)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from sim_python.models.phi_auv import PhiAUV


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "sim_python" / "results" / "stage_00_smoke"
NUM_DIR = OUT_DIR / "numerics"


def _git_short() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT)
        ).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    df = pd.read_parquet(OUT_DIR / "trajectory.parquet")
    with open(OUT_DIR / "summary.json") as f:
        summary = json.load(f)

    phi = PhiAUV()
    R_min_15 = phi.R_min(1.5)

    # Re-do circle fit on the saved probe trajectory.
    probe = pd.read_csv(OUT_DIR / "turn_radius_probe.csv")
    probe_k = probe[probe["segment"] == "kinematic"]
    n_skip = int(0.20 * len(probe_k))
    xk = probe_k["x"].values[n_skip:]
    yk = probe_k["y"].values[n_skip:]
    A = np.column_stack([2.0 * xk, 2.0 * yk, np.ones_like(xk)])
    b = xk * xk + yk * yk
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    xc, yc, c_ = float(sol[0]), float(sol[1]), float(sol[2])
    R_fit = float(np.sqrt(c_ + xc * xc + yc * yc))

    ratio = df["mppi_cost_std"] / df["mppi_cost_mean"].clip(lower=1e-12)

    row = {
        "git_commit_short": _git_short(),
        "git_commit_full": summary["git_commit"],
        "engine": summary["engine"],
        "seed": summary["seed"],
        "n_steps": summary["n_steps"],
        "n_steps_completed": summary["n_steps_completed"],
        "timed_out": summary["timed_out"],
        "t_end_s": summary["t_end"],
        "dt_s": summary["dt"],
        # Tracking
        "x_final_m": float(df["x"].iloc[-1]),
        "y_final_m": float(df["y"].iloc[-1]),
        "psi_final_rad": float(df["psi"].iloc[-1]),
        "sup_e_perp_m": summary["sup_e_perp"],
        "x_target_m": 45.0,
        "x_err_rel_pct": 100.0 * (float(df["x"].iloc[-1]) - 45.0) / 45.0,
        # MPPI non-degeneracy
        "mppi_cost_mean_avg": float(df["mppi_cost_mean"].mean()),
        "mppi_cost_std_avg": float(df["mppi_cost_std"].mean()),
        "mppi_cost_ratio_median": float(ratio.median()),
        "mppi_cost_ratio_min": float(ratio.min()),
        # Latency
        "mppi_lat_p50_ms": summary["mppi_latency_p50_ms"],
        "mppi_lat_p90_ms": summary["mppi_latency_p90_ms"],
        "mppi_lat_p99_ms": summary["mppi_latency_p99_ms"],
        "mppi_lat_mean_ms": summary["mppi_latency_mean_ms"],
        "mppi_lat_max_ms": summary["mppi_latency_max_ms"],
        # Turn-radius probe
        "R_min_1p5_m": R_min_15,
        "R_fit_kinematic_m": R_fit,
        "R_err_rel_pct": 100.0 * (R_fit - R_min_15) / R_min_15,
        # Misc
        "nan_count": summary["nan_count"],
        "runtime_seconds": summary["runtime_seconds"],
    }

    NUM_DIR.mkdir(parents=True, exist_ok=True)
    out = NUM_DIR / "key_metrics.csv"
    pd.DataFrame([row]).to_csv(out, index=False)
    print(f"[key_metrics] wrote {out}")
    for k, v in row.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
