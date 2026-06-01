"""Single-process, headless MC dispatcher for the full-order HoloOcean sweeps.

Drives the locked reduced-order MPPI anchor closed-loop on HoloOcean's Fossen
full-order torpedo (truth plant), one benign trajectory at a time, and writes
schema-parity parquet (`engine="ho"`) per the single-simulation output contract
(accompanying paper, Sec. 5).

Single-process design
---------------------
Single-process, `n_jobs=1`, no joblib loky. HoloOcean holds a live engine handle
per `holoocean.make()` — it is NOT fork/pickle-safe — so rows are run
sequentially in this process (one env per row, made inside the scenario). A
parallel `joblib.Parallel(backend="loky")` path is therefore deliberately
absent. The SIGTERM/SIGINT flush, `pyarrow.parquet.write_table` convention,
category-based schema validation, and `summary.json` with `git_commit` follow
the reduced-order (Python) simulation conventions.

HoloOcean isolation
-------------------
This module imports NO holoocean. The scenario module (which DOES import
holoocean) is imported lazily inside the per-row loop so the dispatcher stays
locally unit-importable on a GPU-less box. Only the scenario touches the GPU.

CLI: `python -m sim_holoocean.mc.dispatcher --config <yaml> --out-dir <dir>`.

Sentinels: `[STARTED]` on line 1, `[PROGRESS i/N]` per row, and `[DONE]` or
`[ERROR <reason>]` as the last line. At startup the HoloOcean version, installed
packages, and a `GPU: <name>` line are printed for the acceptance grep.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from sim_holoocean.mc import schema


# Repo root: sim_holoocean/mc/dispatcher.py → parents[2].
REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Scenario registry — name → "module:function". Resolved lazily so the
# dispatcher never imports holoocean at module import time.
# ---------------------------------------------------------------------------

_SCENARIO_REGISTRY: Dict[str, str] = {
    "mppi_ho_bringup": "sim_holoocean.scenarios.mppi_ho_bringup:simulate_for_dispatcher",
    "sim_to_real_grid": "sim_holoocean.scenarios.sim_to_real_grid:simulate_for_dispatcher",
}


def _resolve_scenario(name: str):
    """Resolve a scenario entry-point `simulate_for_dispatcher` by name (lazy).

    The import happens here (inside the per-row loop's call path), NOT at module
    top-level, so importing the dispatcher does not pull in holoocean.

    Parameters
    ----------
    name : str
        Scenario name; a key of `_SCENARIO_REGISTRY`.

    Returns
    -------
    fn : callable
        `simulate_for_dispatcher(row_cfg: dict) -> (traj_df, summary_dict)`.

    Raises
    ------
    KeyError
        If `name` is not registered.

    Notes
    -----
    Interface contract: the scenario exposes exactly
    `simulate_for_dispatcher(row_cfg) -> (traj_df, summary_dict)`.
    """
    if name not in _SCENARIO_REGISTRY:
        raise KeyError(
            f"unknown scenario {name!r}; registered: {list(_SCENARIO_REGISTRY)}"
        )
    module_path, func_name = _SCENARIO_REGISTRY[name].split(":")
    module = importlib.import_module(module_path)  # imports holoocean transitively
    return getattr(module, func_name)


# ---------------------------------------------------------------------------
# Provenance helpers.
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


def _config_hash(config_path: Path) -> str:
    """Return `sha256[:10]` of the raw yaml config bytes (provenance axis)."""
    try:
        raw = Path(config_path).read_bytes()
        return hashlib.sha256(raw).hexdigest()[:10]
    except Exception as exc:  # pragma: no cover
        return f"err:{exc}"


def _print_env_banner() -> None:
    """Print the HoloOcean version/packages + GPU lines for acceptance grep.

    The dispatcher must NOT import holoocean itself, so the HoloOcean banner is
    obtained out-of-process via `python -c "import holoocean; ..."` (tolerating
    failure — e.g. on a box where holoocean is absent). The GPU line is read from
    `nvidia-smi`. The acceptance check greps the log for the HoloOcean version,
    the installed package list, and the `GPU: <name>` line.
    """
    # HoloOcean version + installed packages (out-of-process; tolerate absence).
    try:
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import holoocean; "
                "print(holoocean.__version__, holoocean.installed_packages())",
            ],
            stderr=subprocess.STDOUT,
            timeout=60,
        ).decode().strip()
        print(f"HoloOcean {out}", flush=True)
    except Exception as exc:  # pragma: no cover — local box has no holoocean
        print(f"HoloOcean <unavailable: {type(exc).__name__}: {exc}>", flush=True)

    # GPU name + free memory (subprocess nvidia-smi; tolerate failure gracefully).
    try:
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.free",
                "--format=csv,noheader",
            ],
            stderr=subprocess.STDOUT,
            timeout=30,
        ).decode().strip()
        # Print one `GPU: <name>` line per device (grep-friendly).
        for line in gpu.splitlines():
            print(f"GPU: {line.strip()}", flush=True)
    except Exception as exc:  # pragma: no cover
        print(f"GPU: <nvidia-smi unavailable: {type(exc).__name__}: {exc}>", flush=True)


# ---------------------------------------------------------------------------
# Grid build (flat row_cfg per the interface contract).
# ---------------------------------------------------------------------------


def _build_rows(cfg: Dict[str, Any], config_hash: str) -> List[Dict[str, Any]]:
    """Build the flat `row_cfg` list — Cartesian product over ALL grid axes.

    Each `row_cfg` is a flat dict =
    global params (`ticks_per_sec, t_end, dt_ctrl, u_target, world, package_name`)
    ∪ the anchor block (`lambda, Sigma_diag, K, H, rollout_dt, cost_w`)
    ∪ one point of the grid Cartesian product. The dispatcher additionally
    threads `config_hash` so the scenario / summary can echo it.

    Generic grid: the rows are the Cartesian product of EVERY list-valued key in
    `cfg['grid']`, taken in a deterministic key order with `seed` last (so
    `PCG64(seed)` is the innermost axis). This handles both a `{path_id, seed}`
    grid (→ `path_id × seed`) and a `{kappa_h_max, u_target, seed}` grid
    (→ `kappa_h_max × u_target × seed`). Each axis value lands as a flat scalar
    on every row, so the scenario's `simulate_for_dispatcher` reads them by name.

    Parameters
    ----------
    cfg : dict
        Parsed yaml. Reads top-level `grid: {<axis>: [...], ..., seed: [...]}`
        and the `anchor:` block; every other top-level scalar (ticks_per_sec,
        t_end, dt_ctrl, world, package_name, engine, scenario) is a global
        param copied into every row.
    config_hash : str
        `sha256[:10]` of the yaml (threaded into each row + the summary).

    Returns
    -------
    rows : list of dict
        Cartesian product of all grid axes, each a flat `row_cfg`.

    Raises
    ------
    KeyError
        If `cfg['grid']` is missing `seed`.
    """
    import itertools

    grid = cfg.get("grid", {})
    if "seed" not in grid:
        raise KeyError("grid must define a 'seed' axis")

    # Deterministic axis order: non-seed axes (in yaml/key order) then seed last,
    # so seed is the innermost (fastest-varying) loop → PCG64(seed) innermost.
    axis_names: List[str] = [k for k in grid.keys() if k != "seed"] + ["seed"]
    axis_values: List[list] = [list(grid[name]) for name in axis_names]

    # Global params = every top-level key except the grid + the anchor block,
    # which are merged in flat. (The anchor's `Sigma_diag` is kept as a 2-list;
    # the scenario reads Sigma_diag[0]/[1] = Sigma_u/Sigma_r.)
    anchor = dict(cfg.get("anchor", {}))
    global_params = {
        k: v for k, v in cfg.items() if k not in ("grid", "anchor")
    }

    rows: List[Dict[str, Any]] = []
    for combo in itertools.product(*axis_values):
        row: Dict[str, Any] = {}
        row.update(global_params)
        row.update(anchor)
        for name, value in zip(axis_names, combo):
            row[name] = int(value) if name == "seed" else value
        row["config_hash"] = config_hash
        rows.append(row)
    return rows


def _row_tag(row_cfg: Dict[str, Any]) -> str:
    """Build a unique, filename-safe per-row tag from the grid axes.

    For a row carrying `path_id` the tag IS the `path_id`
    (`traj_<path_id>_seed<seed>.parquet`). For a row carrying `kappa_h_max` +
    `u_target` (no `path_id`) the tag is `c1_k<κ>_u<u>` so the per-cell
    trajectory parquet names are unique across the (κ, u) grid at a fixed seed.
    Falls back to `path` if neither axis set is present.
    """
    if row_cfg.get("path_id") is not None:
        return str(row_cfg["path_id"])
    if "kappa_h_max" in row_cfg and "u_target" in row_cfg:
        k = float(row_cfg["kappa_h_max"])
        u = float(row_cfg["u_target"])
        return f"c1_k{k:g}_u{u:g}"
    return "path"


# ---------------------------------------------------------------------------
# Summary-row assembly (axes the dispatcher owns + scenario echo).
# ---------------------------------------------------------------------------


def _assemble_summary_row(
    summary_dict: Dict[str, Any],
    row_cfg: Dict[str, Any],
    config_hash: str,
) -> Dict[str, Any]:
    """Merge the scenario's `summary_dict` with the dispatcher-owned axes.

    The scenario echoes the output-contract scalars + the axes it knows
    (path_id, seed, latency_p50/p90/mean). The dispatcher injects/overwrites
    `engine`, `config_hash`, and the anchor axes (lambda, Sigma_u, Sigma_r, K, H,
    ticks_per_sec) from `row_cfg` so the summary frame is complete + canonical.

    Parameters
    ----------
    summary_dict : dict
        The scenario's returned per-run summary.
    row_cfg : dict
        The flat row config (carries the anchor axes).
    config_hash : str
        Yaml hash (provenance).

    Returns
    -------
    row : dict
        A complete summary row matching `schema.SUMMARY_COLUMNS` (modulo the
        OPTIONAL columns, which stay NaN when not probed by this sweep).
    """
    sigma = row_cfg.get("Sigma_diag", [float("nan"), float("nan")])
    out: Dict[str, Any] = dict(summary_dict)  # scenario echo first.
    # Dispatcher-owned axes (overwrite any scenario echo — authoritative).
    out["engine"] = schema.ENGINE
    out["config_hash"] = config_hash
    out.setdefault("path_id", row_cfg.get("path_id"))
    out.setdefault("seed", int(row_cfg.get("seed", -1)))
    out["lambda"] = row_cfg.get("lambda", float("nan"))
    out["Sigma_u"] = float(sigma[0]) if len(sigma) > 0 else float("nan")
    out["Sigma_r"] = float(sigma[1]) if len(sigma) > 1 else float("nan")
    out["K"] = row_cfg.get("K", -1)
    out["H"] = row_cfg.get("H", -1)
    out["ticks_per_sec"] = row_cfg.get("ticks_per_sec", float("nan"))
    # OPTIONAL output-contract probes — NaN when not probed (OPTIONAL in schema).
    for opt in schema.SUMMARY_OPTIONAL:
        out.setdefault(opt, float("nan"))
    out.setdefault("status", "ok")
    out.setdefault("collision_flag", False)
    return out


def _summary_frame(rows: List[Dict[str, Any]]):
    """Build a pandas DataFrame in canonical `SUMMARY_COLUMNS` order.

    Imports pandas lazily (kept out of the module surface; pandas is present on
    the GPU host but may be absent on a minimal local box — this function is
    never called by the local self-test).
    """
    import pandas as pd

    df = pd.DataFrame(rows)
    cols_present = list(df.columns)
    ordered: List[str] = [c for c in schema.SUMMARY_COLUMNS if c in cols_present]
    ordered += [c for c in cols_present if c not in ordered]
    return df[ordered]


# ---------------------------------------------------------------------------
# Public dispatcher entry.
# ---------------------------------------------------------------------------


def run_bringup(config_path: Path, out_dir: Path):
    """End-to-end driver: yaml → rows → sequential scenarios → parquet.

    For each `(path_id, seed)` row: builds the flat `row_cfg`, calls the scenario
    `simulate_for_dispatcher(row_cfg) -> (traj_df, summary_dict)` (the interface
    contract), adds the `engine="ho"` + `config_hash` columns to the trajectory,
    validates via `schema.validate_traj_schema`, writes the per-run trajectory
    parquet `traj_<path_id>_seed<seed>.parquet` incrementally via
    `pyarrow.parquet.write_table`, and accumulates the summary row. At the end the
    accumulated summary → `_summary.parquet` (validated) + `summary.json`.

    Single-process / sequential (the HoloOcean env is not fork-safe). A SIGTERM /
    SIGINT handler flushes whatever summary rows have accumulated.

    Parameters
    ----------
    config_path : Path
        Path to a bring-up config yaml.
    out_dir : Path
        Output directory (created if missing).

    Returns
    -------
    df : pandas.DataFrame
        The accumulated summary table (already written to `_summary.parquet`).
    """
    import pandas as pd  # lazy: may be absent on a minimal box; present on host.

    config_path = Path(config_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    scenario_name: str = cfg["scenario"]
    config_hash = _config_hash(config_path)
    git_sha = _git_commit()

    rows = _build_rows(cfg, config_hash)
    n_rows = len(rows)

    print(
        f"[dispatcher] scenario={scenario_name} rows={n_rows} "
        f"single-process (n_jobs=1, no joblib) "
        f"git={git_sha[:12]} config_hash={config_hash}",
        flush=True,
    )

    t0 = time.perf_counter()
    summary_parquet = out_dir / "_summary.parquet"

    # Accumulator captured by the SIGTERM handler so a graceful kill flushes.
    summary_rows: List[Dict[str, Any]] = []

    def _handler(signum, frame):  # pragma: no cover — signal path
        try:
            if summary_rows:
                df_partial = _summary_frame(summary_rows)
                table_partial = pa.Table.from_pandas(
                    df_partial, preserve_index=False
                )
                pq.write_table(table_partial, summary_parquet)
                print(
                    f"[dispatcher] signal {signum} caught: flushed "
                    f"{len(summary_rows)} summary rows to {summary_parquet}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[dispatcher] signal-handler flush failed: {exc}", flush=True)
        print(f"[ERROR signal:{signum}]", flush=True)
        raise SystemExit(2)

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)

    # Resolve the scenario lazily (imports holoocean transitively, only now).
    simulate_for_dispatcher = _resolve_scenario(scenario_name)

    n_ok = 0
    n_fail = 0
    for i, row_cfg in enumerate(rows, start=1):
        # Per-row tag: a unique, filename-safe identifier built from the grid
        # axes. For a path_id grid this reproduces `path_id`; for a
        # kappa_h_max × u_target grid (no path_id) it is `c1_k<κ>_u<u>` so
        # trajectory parquet names do not collide across κ/u cells at one seed.
        path_id = _row_tag(row_cfg)
        # Echo the tag back so the scenario/summary path_id (string axis) is set.
        row_cfg.setdefault("path_id", path_id)
        seed = int(row_cfg.get("seed", -1))
        try:
            # === Interface contract: (traj_df, summary_dict) ================
            traj_df, summary_dict = simulate_for_dispatcher(row_cfg)

            # Add the constant `engine="ho"` + `config_hash` columns to the
            # trajectory frame, then validate against the output + engine schema.
            traj_df = traj_df.copy()
            traj_df["engine"] = schema.ENGINE
            traj_df["config_hash"] = config_hash
            schema.validate_traj_schema(traj_df, strict=True)

            # Per-run trajectory parquet (incremental write — one per row).
            traj_path = out_dir / f"traj_{path_id}_seed{seed}.parquet"
            traj_table = pa.Table.from_pandas(traj_df, preserve_index=False)
            pq.write_table(traj_table, traj_path)

            summary_row = _assemble_summary_row(summary_dict, row_cfg, config_hash)
            summary_rows.append(summary_row)
            status = str(summary_row.get("status", "ok"))
            if status == "ok":
                n_ok += 1
            else:
                n_fail += 1
            print(
                f"[PROGRESS {i}/{n_rows}] path_id={path_id} seed={seed} "
                f"status={status} n_steps={len(traj_df)} "
                f"sup_e_perp={summary_row.get('sup_e_perp', float('nan'))} "
                f"-> {traj_path.name}",
                flush=True,
            )
        except Exception as exc:  # defensive: never abort the loop.
            n_fail += 1
            tb = traceback.format_exc()
            print(
                f"[PROGRESS {i}/{n_rows}] path_id={path_id} seed={seed} "
                f"FAILED: {type(exc).__name__}: {exc}",
                flush=True,
            )
            print(tb, flush=True)
            # Record a fail summary row (schema-complete, NaN scalars).
            fail_row = _assemble_summary_row(
                {
                    "sup_e_perp": float("nan"),
                    "collision_flag": False,
                    "lost_flag": True,
                    "latency_p50": float("nan"),
                    "latency_p90": float("nan"),
                    "latency_mean": float("nan"),
                    "status": f"fail:{type(exc).__name__}:{exc!s}",
                },
                row_cfg,
                config_hash,
            )
            summary_rows.append(fail_row)

    runtime_s = time.perf_counter() - t0

    # ---- Write summary parquet + summary.json --------------------------------
    df = _summary_frame(summary_rows)
    try:
        schema.validate_summary_schema(df, strict=True)
        schema_ok = True
        schema_err: Optional[str] = None
    except ValueError as exc:
        schema_ok = False
        schema_err = str(exc)
        print(f"[dispatcher] summary schema validation FAILED: {schema_err}", flush=True)

    summary_table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(summary_table, summary_parquet)

    summary_json = {
        "git_commit": git_sha,
        "config_path": str(config_path.resolve()),
        "config_hash": config_hash,
        "scenario": scenario_name,
        "engine": schema.ENGINE,
        "n_rows": int(n_rows),
        "n_ok": int(n_ok),
        "n_fail": int(n_fail),
        "runtime_s": float(runtime_s),
        "n_jobs": 1,
        "schema_ok": bool(schema_ok),
        "schema_err": schema_err,
        "summary_parquet": str(summary_parquet.resolve()),
        "columns": list(df.columns),
        "row_shape": list(df.shape),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary_json, f, indent=2)

    print(
        f"[dispatcher] wrote {summary_parquet} "
        f"(n_ok={n_ok}/{n_rows}, n_fail={n_fail}, schema_ok={schema_ok}, "
        f"runtime={runtime_s:.1f}s)",
        flush=True,
    )
    return df


# ---------------------------------------------------------------------------
# CLI entry.
# ---------------------------------------------------------------------------


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sim_holoocean.mc.dispatcher",
        description="Single-process HoloOcean (full-order Fossen) MPPI dispatcher.",
    )
    p.add_argument(
        "--config", type=Path, required=True,
        help="Path to the bring-up yaml (e.g. sim_holoocean/configs/stage_HA_bringup.yaml).",
    )
    p.add_argument(
        "--out-dir", type=Path, required=True, dest="out_dir",
        help="Output directory (traj_*.parquet + _summary.parquet + summary.json).",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry: print `[STARTED]`, run the bring-up, print `[DONE]`/`[ERROR …]`.

    The first printed line is `[STARTED]` and the last is `[DONE]` (success) or
    `[ERROR <reason>]` (failure) — the sentinel contract the remote runner greps.
    The HoloOcean / GPU banner is printed right after `[STARTED]` for the
    acceptance grep.

    Parameters
    ----------
    argv : list of str, optional
        Argument vector (defaults to `sys.argv[1:]`).

    Returns
    -------
    code : int
        0 on success; 1 on a top-level failure.
    """
    print("[STARTED]", flush=True)
    _print_env_banner()
    args = _build_argparser().parse_args(argv)
    try:
        run_bringup(config_path=args.config, out_dir=args.out_dir)
    except Exception as exc:
        traceback.print_exc()
        print(f"[ERROR {type(exc).__name__}: {exc}]", flush=True)
        return 1
    print("[DONE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
