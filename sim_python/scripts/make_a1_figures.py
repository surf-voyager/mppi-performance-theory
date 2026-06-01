"""Generate the 3 trajectory/MPPI figures from the smoke-test run.

Produces PNG + PDF for:
  fig_00_xy_trajectory.png/.pdf      — x vs y zoomed to e_perp scale
  fig_00_mppi_cost_dist.png/.pdf     — MPPI per-step cost mean/std + ratio
  fig_00_latency_hist.png/.pdf       — MPPI single-step latency histogram

Run:
  PYTHONPATH=. python sim_python/scripts/make_a1_figures.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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


def main() -> int:
    df = pd.read_parquet(OUT_DIR / "trajectory.parquet")
    with open(OUT_DIR / "summary.json") as f:
        summary = json.load(f)
    git_hash = _git_short()
    seed = summary["seed"]
    caption_base = f"config_hash={git_hash} seed={seed}"

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Fig: x-y trajectory, y-axis zoomed to e_perp scale
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.0, 3.0))
    ax.plot(df["x"], df["y"], color="C0", lw=1.0, label="AUV trajectory")
    ax.axhline(0.0, color="k", lw=0.8, ls="--", alpha=0.6,
               label="reference path (y=0)")
    sup_e = float(df["e_perp"].abs().max())
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_ylim(-0.05, 0.05)
    ax.set_title(
        f"Straight-path tracking (sup|e_perp|={sup_e:.4f} m)"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    cap = (f"{caption_base}  |  Theory: tracking-error bound epsilon_track "
           f"(<0.1 m hull tol); empirical sup|e_perp|={sup_e:.4f} m")
    fig.text(0.02, 0.02, cap, fontsize=7, family="monospace")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG_DIR / "fig_00_xy_trajectory.png", dpi=150)
    fig.savefig(FIG_DIR / "fig_00_xy_trajectory.pdf", format="pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig: MPPI per-step cost distribution (mean / std / ratio)
    # ------------------------------------------------------------------
    ratio = df["mppi_cost_std"] / df["mppi_cost_mean"].clip(lower=1e-12)
    median_ratio = float(ratio.median())
    min_ratio = float(ratio.min())

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.4))
    ax0 = axes[0]
    ax0.plot(df["t"], df["mppi_cost_mean"], color="C0", lw=0.7,
             label="cost_mean over K=20 rollouts")
    ax0.plot(df["t"], df["mppi_cost_std"], color="C3", lw=0.7,
             label="cost_std over K=20 rollouts")
    ax0.set_xlabel("t [s]")
    ax0.set_ylabel("MPPI rollout cost [—]")
    ax0.set_title("MPPI rollout-cost mean/std vs t")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="best", fontsize=8)

    ax1 = axes[1]
    ax1.hist(ratio, bins=50, color="C2", alpha=0.85,
             edgecolor="k", lw=0.3)
    ax1.axvline(0.01, color="k", ls="--", lw=1.0,
                label="degenerate threshold std/mean=0.01")
    ax1.axvline(median_ratio, color="C1", ls="-", lw=1.0,
                label=f"median={median_ratio:.3f}")
    ax1.set_xlabel("std/mean over K rollouts [—]")
    ax1.set_ylabel("count [—]")
    ax1.set_title("Cost dispersion (non-degeneracy check)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", fontsize=8)

    fig.suptitle("MPPI cost distribution (K=20 rollouts/step)",
                 fontsize=11)
    cap = (f"{caption_base}  |  Theory: free-energy softmax weighting "
           f"(accompanying paper, Sec. 2.2); non-degenerate iff std/mean > 0.01")
    fig.text(0.02, 0.005, cap, fontsize=7, family="monospace")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(FIG_DIR / "fig_00_mppi_cost_dist.png", dpi=150)
    fig.savefig(FIG_DIR / "fig_00_mppi_cost_dist.pdf", format="pdf")
    plt.close(fig)

    print(f"[a1_figs] cost std/mean: median={median_ratio:.4f} "
          f"min={min_ratio:.4f}")

    # ------------------------------------------------------------------
    # Fig: MPPI single-step latency histogram + 50 ms hard line
    # ------------------------------------------------------------------
    lat = df["mppi_latency_ms"].values
    p50 = float(np.quantile(lat, 0.50))
    p90 = float(np.quantile(lat, 0.90))
    p99 = float(np.quantile(lat, 0.99))

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.hist(lat, bins=60, color="C4", alpha=0.85, edgecolor="k", lw=0.3)
    ax.axvline(50.0, color="k", ls="--", lw=1.2,
               label="50 ms hard tolerance (20 Hz x 2)")
    ax.axvline(p50, color="C0", ls="-", lw=1.0,
               label=f"p50={p50:.2f} ms")
    ax.axvline(p90, color="C1", ls="-", lw=1.0,
               label=f"p90={p90:.2f} ms")
    ax.axvline(p99, color="C3", ls=":", lw=1.0,
               label=f"p99={p99:.2f} ms")
    ax.set_xlabel("MPPI single-step wall-time [ms]")
    ax.set_ylabel("count [—]")
    ax.set_title("MPPI per-step latency (K=20, H=20, CPU)")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="best", fontsize=8)
    cap = (f"{caption_base}  |  Theory: 50 ms = 20 Hz x 2 hard cap; "
           f"warm-up tick already dropped")
    fig.text(0.02, 0.02, cap, fontsize=7, family="monospace")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG_DIR / "fig_00_latency_hist.png", dpi=150)
    fig.savefig(FIG_DIR / "fig_00_latency_hist.pdf", format="pdf")
    plt.close(fig)

    print(f"[a1_figs] latency p50={p50:.2f} p90={p90:.2f} "
          f"p99={p99:.2f} max={lat.max():.2f} ms")

    print("[a1_figs] figures written to", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
