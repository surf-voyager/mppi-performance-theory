"""Joblib-parallel MC dispatcher for the parameter sweeps.

Behaviour:
- Read a yaml config (`stage_01_anchor.yaml`-shaped).
- Build the row list via `sampler_lhs.make_grid`.
- Look up the scenario function by `config['scenario']` string.
- Dispatch `joblib.Parallel(n_jobs=N, backend='loky', timeout=…)`
  over rows; each job runs the scenario with a per-row `np.random.
  Generator(np.random.PCG64(seed))` constructed *inside* the scenario.
- Catch per-row exceptions and record `{status: 'fail', error: str(e)}`.
- Validate the result frame against `mc.schema.STAGE_01_COLUMNS`.
- Write `mc.parquet` via `pyarrow.parquet.write_table` (NOT
  `pandas.to_parquet`) and `summary.json` with `git_commit`.

CLI: `python -m sim_python.mc.dispatcher --config <yaml> --out <dir>`.
"""

from __future__ import annotations

import argparse
import importlib
import json
import signal
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from joblib import Parallel, delayed

from sim_python.mc import schema
from sim_python.mc.sampler_lhs import make_grid


REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Scenario registry — name → import path.
# ---------------------------------------------------------------------------

_SCENARIO_REGISTRY: Dict[str, str] = {
    "benign_tracking":    "sim_python.scenarios.benign_tracking:simulate_benign",
    "c1_probe":           "sim_python.scenarios.c1_probe:simulate_for_dispatcher",
    "c1_vertical_probe":  "sim_python.scenarios.c1_vertical_probe:simulate_for_dispatcher",
    # C2 bandwidth probes (accompanying paper, Sec. 3.2 / 4.2):
    "c2_bandwidth_probe": "sim_python.scenarios.c2_bandwidth_probe:simulate_for_dispatcher",
    "c2_non_accumulation_probe": "sim_python.scenarios.c2_non_accumulation_probe:simulate_for_dispatcher",
    # C3 sampling-coverage + boundary-crossing probes (Sec. 3.3 / 4.2):
    "c3_coverage":      "sim_python.scenarios.c3_coverage:simulate_for_dispatcher",
    "gumbel_crossing":  "sim_python.scenarios.gumbel_crossing:simulate_for_dispatcher",
    # Theorem 1 finite-N bound (Sec. 3.4 / 4.3):
    "theorem1_finiteN": "sim_python.scenarios.theorem1_finiteN:simulate_for_dispatcher",
    # No-accumulation spiral probe (Sec. 3.5 / 4.3):
    "N8_spiral_probe": "sim_python.scenarios.N8_spiral_probe:simulate_for_dispatcher",
    # Corridor fixed-point iteration (Sec. 3.6):
    "d17_iteration": "sim_python.scenarios.d17_iteration:simulate_for_dispatcher",
    # Long-run boundary-crossing rate (Sec. 3.7 / 4.4):
    "long_run_renewal": "sim_python.scenarios.long_run_renewal:simulate_for_dispatcher",
}


def _resolve_scenario(name: str) -> Callable[..., Dict[str, Any]]:
    """Look up a scenario function by name.

    Parameters
    ----------
    name : str
        Scenario name, matching a key in `_SCENARIO_REGISTRY`.

    Returns
    -------
    fn : callable
        The scenario function (signature `(anchor_dict, phi_auv, seed)
        → dict`).

    Raises
    ------
    KeyError
        If `name` is not registered.
    """
    if name not in _SCENARIO_REGISTRY:
        raise KeyError(
            f"unknown scenario {name!r}; registered: {list(_SCENARIO_REGISTRY)}"
        )
    module_path, func_name = _SCENARIO_REGISTRY[name].split(":")
    module = importlib.import_module(module_path)
    return getattr(module, func_name)


# ---------------------------------------------------------------------------
# Git commit helper.
# ---------------------------------------------------------------------------


def _git_commit() -> str:
    """Return current HEAD sha (full sha1) or `unknown:<error>`."""
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT)
            )
            .decode()
            .strip()
        )
    except Exception as exc:  # pragma: no cover
        return f"unknown:{exc}"


# ---------------------------------------------------------------------------
# Per-row worker (top-level → joblib loky can pickle it).
# ---------------------------------------------------------------------------


def _run_row(
    row: Dict[str, Any],
    anchor_base: Dict[str, Any],
    scenario_name: str,
) -> Dict[str, Any]:
    """Run a single MC row in a worker process.

    Constructs the per-row anchor dict (anchor_base ∪ row's grid point),
    instantiates a fresh PhiAUV inside the worker (cheap; avoids pickling),
    and dispatches to the registered scenario.

    Catches any exception and records it as `status='fail'` so the
    dispatcher main loop never aborts.
    """
    # Local imports keep loky pickling lightweight.
    from sim_python.models.phi_auv import PhiAUV

    try:
        # Per-row anchor dict: base ∪ ALL row keys (except seed/_row_idx
        # which are passed separately). The scenario reads what it needs
        # from the top-level keys; this generalises the mppi-only
        # (lambda, Sigma_scale, K, H) merge to arbitrary additional axes
        # (kappa_h_max, u_target, V_bar_c, controller, gamma_path_deg, ...).
        anchor = dict(anchor_base)
        for key, val in row.items():
            if key in ("seed", "_row_idx"):
                continue
            anchor[key] = val

        seed = int(row["seed"])
        phi = PhiAUV()
        scenario_fn = _resolve_scenario(scenario_name)
        result = scenario_fn(anchor, phi, seed)

        # Inject row metadata in case the scenario didn't echo it.
        # (Backwards-compatible with the mppi axes for legacy parquets.)
        for key, val in row.items():
            if key in ("seed", "_row_idx"):
                continue
            if key not in result:
                result[key] = val
        if "seed" not in result:
            result["seed"] = seed
        # Carry the row index for traceability (optional).
        if "_row_idx" in row:
            result["_row_idx"] = row["_row_idx"]
        return result
    except Exception as exc:  # pragma: no cover — defensive
        return {
            "seed": int(row.get("seed", -1)),
            "lambda": float(row.get("lambda", float("nan"))),
            "Sigma_scale": float(row.get("Sigma_scale", float("nan"))),
            "K": int(row.get("K", -1)),
            "H": int(row.get("H", -1)),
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
            "anchor_hash": "",
            "status": f"fail:{type(exc).__name__}:{exc!s}",
        }


# ---------------------------------------------------------------------------
# Public dispatcher entry.
# ---------------------------------------------------------------------------


def run_mc(
    config_path: Path,
    out_dir: Path,
    *,
    smoke_rows: Optional[int] = None,
    log_every_s: float = 60.0,
) -> pd.DataFrame:
    """End-to-end dispatcher: yaml → grid → parallel scenarios → parquet.

    Parameters
    ----------
    config_path : Path
        Path to a yaml config matching `stage_01_anchor.yaml` shape.
    out_dir : Path
        Output directory (created if missing). Writes `mc.parquet` and
        `summary.json` here.
    smoke_rows : int, optional
        If set, truncate the grid to the first `smoke_rows` rows (CI /
        dispatcher self-test). Default None → run full grid.
    log_every_s : float, default 60.0
        Progress log interval (informational; joblib backend governs the
        actual job-completion timing).

    Returns
    -------
    df : pandas.DataFrame
        Result table (one row per grid point × seed). Already written to
        disk; returned for in-process inspection.
    """
    config_path = Path(config_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    scenario_name: str = cfg["scenario"]
    rows = make_grid(cfg)
    if smoke_rows is not None:
        rows = rows[: int(smoke_rows)]

    n_rows = len(rows)
    parallel_cfg = cfg.get("parallel", {})
    n_jobs: int = int(parallel_cfg.get("n_jobs", 1))
    timeout_s: float = float(parallel_cfg.get("timeout_s", 3600.0))

    git_sha = _git_commit()
    cfg["git_commit"] = git_sha

    # Build the anchor_base dict (everything *except* the per-row grid axes).
    # Scenarios will overlay `(lambda, Sigma_scale, K, H)` from the row.
    anchor_base = dict(cfg)

    print(
        f"[dispatcher] scenario={scenario_name} rows={n_rows} "
        f"n_jobs={n_jobs} timeout_s={timeout_s} git={git_sha[:12]}",
        flush=True,
    )

    t0 = time.perf_counter()
    parquet_path = out_dir / "mc.parquet"

    # Defensive: shared list captured by SIGTERM handler so a graceful
    # kill flushes whatever's been accumulated so far.
    results_so_far: List[Dict[str, Any]] = []

    def _handler(signum, frame):
        try:
            if results_so_far:
                df_partial = pd.DataFrame(results_so_far)
                table_partial = pa.Table.from_pandas(
                    df_partial, preserve_index=False
                )
                pq.write_table(table_partial, parquet_path)
                print(
                    f"[dispatcher] signal {signum} caught: wrote "
                    f"{len(results_so_far)} rows to {parquet_path}",
                    flush=True,
                )
        except Exception as exc:
            print(
                f"[dispatcher] signal handler write failed: {exc}",
                flush=True,
            )
        raise SystemExit(2)

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)

    # Use generator-style return for incremental writes (defensive against
    # timeout/kill). joblib >=1.3 yields results as they complete.
    parallel_gen = Parallel(
        n_jobs=n_jobs,
        backend="loky",
        timeout=timeout_s,
        return_as="generator",
    )
    result_iter = parallel_gen(
        delayed(_run_row)(row, anchor_base, scenario_name) for row in rows
    )

    write_every = 60  # rows
    for i, result in enumerate(result_iter, start=1):
        results_so_far.append(result)
        if i % write_every == 0:
            # Incremental write (overwrites previous incremental write).
            try:
                df_partial = pd.DataFrame(results_so_far)
                table_partial = pa.Table.from_pandas(
                    df_partial, preserve_index=False
                )
                pq.write_table(table_partial, parquet_path)
                print(
                    f"[dispatcher] incremental write: {i}/{n_rows} rows",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[dispatcher] WARN: incremental write failed at "
                    f"row {i}: {exc}",
                    flush=True,
                )

    results: List[Dict[str, Any]] = results_so_far
    runtime_s = time.perf_counter() - t0
    _ = log_every_s  # joblib loky doesn't give a callback hook; reserved.

    print(f"[dispatcher] done: {n_rows} rows in {runtime_s:.1f} s", flush=True)

    # Build the result frame in the canonical column order.
    df = pd.DataFrame(results)
    # Reorder: required first, optional next, extras last.
    cols_present = list(df.columns)
    ordered: List[str] = []
    for c in schema.STAGE_01_COLUMNS + schema.STAGE_01_OPTIONAL:
        if c in cols_present:
            ordered.append(c)
    ordered += [c for c in cols_present if c not in ordered]
    df = df[ordered]

    # Validate.
    try:
        schema.validate_schema(df, strict=True)
        schema_ok = True
        schema_err: Optional[str] = None
    except ValueError as exc:
        schema_ok = False
        schema_err = str(exc)
        print(f"[dispatcher] schema validation FAILED: {schema_err}", flush=True)

    # ---- Write outputs --------------------------------------------------
    # parquet_path defined above (used by SIGTERM handler + incremental writes).
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, parquet_path)

    n_ok = int((df["status"] == "ok").sum()) if "status" in df.columns else 0

    summary = {
        "git_commit": git_sha,
        "config_path": str(config_path.resolve()),
        "scenario": scenario_name,
        "n_rows": int(n_rows),
        "n_ok": int(n_ok),
        "n_fail": int(n_rows - n_ok),
        "runtime_s": float(runtime_s),
        "n_jobs": n_jobs,
        "schema_ok": bool(schema_ok),
        "schema_err": schema_err,
        "parquet_path": str(parquet_path.resolve()),
        "columns": list(df.columns),
        "row_shape": list(df.shape),
        "smoke_rows": smoke_rows,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[dispatcher] wrote {parquet_path} "
        f"(n_ok={n_ok}/{n_rows}, schema_ok={schema_ok})",
        flush=True,
    )

    return df


# ---------------------------------------------------------------------------
# CLI entry.
# ---------------------------------------------------------------------------


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sim_python.mc.dispatcher",
        description="Joblib-parallel Monte Carlo sweep dispatcher.",
    )
    p.add_argument(
        "--config", type=Path, required=True,
        help="Path to the sweep yaml (e.g., sim_python/configs/stage_01_anchor.yaml).",
    )
    p.add_argument(
        "--out", type=Path, required=True,
        help="Output directory (mc.parquet + summary.json written here).",
    )
    p.add_argument(
        "--smoke", type=int, default=None,
        help="Truncate grid to first N rows (dispatcher self-test).",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_argparser().parse_args(argv)
    run_mc(
        config_path=args.config,
        out_dir=args.out,
        smoke_rows=args.smoke,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
