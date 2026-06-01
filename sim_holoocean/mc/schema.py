"""Trajectory + summary parquet column schema for the HoloOcean runs.

Implements the single-simulation output contract for the full-order HoloOcean
simulation (truth = Fossen full-order torpedo) — schema parity with the
reduced-order (Python) simulation plus a constant `engine="ho"` string column
added at write time (accompanying paper, Sec. 5).

The single-simulation contract returns the per-run scalars:
    `(sup|e_⊥|, collision_flag, lost_flag, coverage_count, δ_onset_emp, Δ₃)`
plus determinism inputs `(Π_path, Θ_MPPI, V̄_c, seed)`. The bring-up sweep also
logs the per-step trajectory so the closed loop on the Fossen plant is fully
reconstructable locally after fetch.

This module exposes:
- `TRAJ_COLUMNS`         — ordered per-step trajectory columns.
- `SUMMARY_COLUMNS`      — ordered per-run summary scalars + config axes.
- `SUMMARY_OPTIONAL`     — summary columns a bring-up sweep leaves unprobed
                           (NaN-tolerated).
- `ENGINE`               — the constant `"ho"` engine tag (string column value).
- `TRAJ_DTYPES`          — expected dtype *category* per trajectory column.
- `SUMMARY_DTYPES`       — expected dtype *category* per summary column.
- `validate_traj_schema(df, *, strict=True)`    — strict column/dtype check.
- `validate_summary_schema(df, *, strict=True)` — strict column/dtype check.

This module imports NO holoocean (it is pure-arithmetic + numpy) so it is locally
unit-importable and self-testable. The category-based validation mirrors the
reduced-order (Python) simulation's schema for data parity.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np


# ---------------------------------------------------------------------------
# Engine tag.
# ---------------------------------------------------------------------------

#: Constant engine identifier; added as a string column to every parquet at
#: write time by the dispatcher (sim-to-real provenance).
ENGINE: str = "ho"


# ---------------------------------------------------------------------------
# Trajectory parquet (per-step) — the per-step output contract.
# ---------------------------------------------------------------------------

#: Per-step trajectory columns — EXACTLY the per-step output contract.
#: `engine` is appended as a constant string column at write time by the
#: dispatcher (so the written parquet carries 15 columns: these 14 + `engine`).
TRAJ_COLUMNS: List[str] = [
    "t",                 # s, sim time (= state["t"], HoloOcean tick clock)
    "x",                 # m, NED north (eta[0])
    "y",                 # m, NED east  (eta[1])
    "psi",               # rad, yaw (eta[5])
    "u",                 # m/s, body-frame surge (nu[0])
    "r",                 # rad/s, yaw rate (nu[5])
    "u_cmd",             # m/s, MPPI surge setpoint
    "r_cmd",             # rad/s, MPPI yaw-rate setpoint
    "e_perp",            # m, Frenet cross-track error
    "e_psi",             # rad, Frenet heading error
    "s",                 # m, Frenet arclength
    "mppi_cost_mean",    # mean rollout cost this control step
    "mppi_cost_std",     # std rollout cost this control step
    "mppi_latency_ms",   # ms, wall-clock of the MPPI solve
]

#: Column appended at write time (NOT part of the scenario's returned frame).
TRAJ_ENGINE_COLUMN: str = "engine"

#: Expected dtype *category* per trajectory column. We check the category
#: ('numeric' / 'bool' / 'string') rather than the exact dtype because pandas /
#: pyarrow may upcast (e.g. int → float64 on a column carrying NaN).
TRAJ_DTYPES: Dict[str, str] = {
    "t": "numeric",
    "x": "numeric",
    "y": "numeric",
    "psi": "numeric",
    "u": "numeric",
    "r": "numeric",
    "u_cmd": "numeric",
    "r_cmd": "numeric",
    "e_perp": "numeric",
    "e_psi": "numeric",
    "s": "numeric",
    "mppi_cost_mean": "numeric",
    "mppi_cost_std": "numeric",
    "mppi_latency_ms": "numeric",
    "engine": "string",
}


# ---------------------------------------------------------------------------
# Summary parquet (per-run) — §4.1 output contract + config axes.
# ---------------------------------------------------------------------------

#: Per-run summary columns. The output-contract scalars come first, then
#: the config axes (anchor + grid identifiers), then `engine` / `config_hash` /
#: `status` provenance. `coverage_count` / `delta_onset_emp` / `Delta_3` are
#: NOT probed by the bring-up sweep — declared OPTIONAL (NaN-tolerated) below.
SUMMARY_COLUMNS: List[str] = [
    # Output-contract scalars.
    "sup_e_perp",        # m, sup|e_⊥| over the run (sim-to-real datapoint)
    "collision_flag",    # bool, obstacle contact (False when no obstacles)
    "lost_flag",         # bool, divergence (sup_e_perp > 2.0 m or status != 'ok')
    "coverage_count",    # OPTIONAL — NaN when not probed
    "delta_onset_emp",   # OPTIONAL — NaN when not probed
    "Delta_3",           # OPTIONAL — NaN when not probed
    # Config axes (anchor + grid identifiers).
    "path_id",           # str, benign path identifier
    "seed",              # int, deterministic per-row seed
    "lambda",            # MPPI temperature (anchor)
    "Sigma_u",           # u_cmd noise variance (anchor Sigma_diag[0])
    "Sigma_r",           # r_cmd noise variance (anchor Sigma_diag[1])
    "K",                 # MPPI sample count (anchor)
    "H",                 # MPPI horizon (anchor)
    "ticks_per_sec",     # HoloOcean Fossen integration rate
    # Latency datapoints (warm-up tick dropped — see scenario).
    "latency_p50",       # ms
    "latency_p90",       # ms
    "latency_mean",      # ms
    # Provenance.
    "engine",            # str, "ho"
    "config_hash",       # str, sha256[:10] of the yaml config
    "status",            # str, "ok" / "nan_state" / "fail:..."
]

#: Optional summary columns — not probed by the bring-up sweep; NaN-tolerated,
#: no failure if absent.
SUMMARY_OPTIONAL: List[str] = [
    "coverage_count",
    "delta_onset_emp",
    "Delta_3",
]

#: Expected dtype *category* per summary column.
SUMMARY_DTYPES: Dict[str, str] = {
    "sup_e_perp": "numeric",
    "collision_flag": "bool",
    "lost_flag": "bool",
    "coverage_count": "numeric",
    "delta_onset_emp": "numeric",
    "Delta_3": "numeric",
    "path_id": "string",
    "seed": "numeric",
    "lambda": "numeric",
    "Sigma_u": "numeric",
    "Sigma_r": "numeric",
    "K": "numeric",
    "H": "numeric",
    "ticks_per_sec": "numeric",
    "latency_p50": "numeric",
    "latency_p90": "numeric",
    "latency_mean": "numeric",
    "engine": "string",
    "config_hash": "string",
    "status": "string",
}


# ---------------------------------------------------------------------------
# Dtype-category helper + validators.
# ---------------------------------------------------------------------------


def _dtype_category(dtype) -> str:
    """Map a pandas/numpy dtype to one of {'numeric', 'bool', 'string'}.

    Category-based, so the bool→numeric upcast pandas/pyarrow may apply is
    tolerated downstream.
    """
    if dtype == bool or dtype == np.bool_:
        return "bool"
    if np.issubdtype(dtype, np.number):
        return "numeric"
    return "string"


def _validate_columns(
    df,
    required: List[str],
    optional: List[str],
    dtypes: Dict[str, str],
    *,
    label: str,
    strict: bool,
) -> bool:
    """Shared column-presence + dtype-category check (raises on missing/mismatch).

    Parameters
    ----------
    df : pandas.DataFrame (or duck-typed frame with `.columns` + `df[col].dtype`)
        Candidate result table.
    required : list of str
        Columns that MUST be present (raise/return-False on absence).
    optional : list of str
        Columns whose absence is tolerated; if present, the dtype is still
        checked.
    dtypes : dict[str, str]
        `column -> expected category` map.
    label : str
        Schema label for error messages ('traj' / 'summary').
    strict : bool
        If True, raise `ValueError` on the first issue; else return False.

    Returns
    -------
    ok : bool

    Raises
    ------
    ValueError
        When `strict=True` and a required column is missing or a present
        column's dtype category mismatches.
    """
    cols = list(df.columns)
    missing = [c for c in required if c not in cols and c not in optional]
    if missing:
        msg = f"validate_{label}_schema: missing required columns: {missing}"
        if strict:
            raise ValueError(msg)
        return False

    for col, expected_cat in dtypes.items():
        if col not in cols:
            # Absent optional column: tolerated (not yet probed).
            if col in optional:
                continue
            # Absent required column already caught above; defensive skip.
            continue
        actual_cat = _dtype_category(df[col].dtype)
        # Numeric expected: accept bool too (0/1 cast safe).
        if expected_cat == "numeric" and actual_cat == "bool":
            continue
        if actual_cat != expected_cat:
            msg = (
                f"validate_{label}_schema: column {col!r} expected "
                f"{expected_cat} dtype, got {actual_cat} ({df[col].dtype})"
            )
            if strict:
                raise ValueError(msg)
            return False
    return True


def validate_traj_schema(df, *, strict: bool = True) -> bool:
    """Validate a per-step trajectory frame against the output + `engine` contract.

    Checks that `df` carries exactly the 14 `TRAJ_COLUMNS` plus the appended
    `engine` string column, each with the expected dtype category. Used by the
    dispatcher before every per-run parquet write and by the local schema-parity
    check after fetch.

    Parameters
    ----------
    df : pandas.DataFrame
        Candidate trajectory table (post `engine` injection by the dispatcher).
    strict : bool, default True
        If True, raise `ValueError` on the first missing column or dtype
        mismatch; else return False.

    Returns
    -------
    ok : bool
        True iff every required trajectory column (+ `engine`) is present with
        the expected dtype category.

    Raises
    ------
    ValueError
        When `strict=True` and the schema does not match.
    """
    required = TRAJ_COLUMNS + [TRAJ_ENGINE_COLUMN]
    return _validate_columns(
        df, required, optional=[], dtypes=TRAJ_DTYPES, label="traj", strict=strict
    )


def validate_summary_schema(df, *, strict: bool = True) -> bool:
    """Validate a per-run summary frame against the output contract + axes.

    Checks that `df` carries the required summary scalars (sup_e_perp,
    collision_flag, lost_flag, …) plus config axes + provenance, each with the
    expected dtype category. `coverage_count` / `delta_onset_emp` / `Delta_3`
    are OPTIONAL (NaN-tolerated; absence does not fail).

    Parameters
    ----------
    df : pandas.DataFrame
        Candidate summary table.
    strict : bool, default True
        If True, raise `ValueError` on the first issue; else return False.

    Returns
    -------
    ok : bool

    Raises
    ------
    ValueError
        When `strict=True` and a required column is missing or mismatched.
    """
    return _validate_columns(
        df,
        SUMMARY_COLUMNS,
        optional=SUMMARY_OPTIONAL,
        dtypes=SUMMARY_DTYPES,
        label="summary",
        strict=strict,
    )


# ---------------------------------------------------------------------------
# Pure-arithmetic __main__ self-test (NO holoocean / NO sim execution).
#
# A minimal box may lack pandas/pyarrow; we therefore self-test against a tiny
# duck-typed frame stub exposing exactly `.columns` + `frame[col].dtype`, the
# only surface `validate_*` touches. This validates the schema arithmetic
# (column sets + dtype-category logic) without importing pandas or holoocean.
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    class _Col:
        """Minimal column proxy exposing a numpy `.dtype` (validator surface)."""

        def __init__(self, values: list) -> None:
            self._arr = np.asarray(values)

        @property
        def dtype(self):
            return self._arr.dtype

    class _ToyFrame:
        """2-row duck-typed frame: `.columns` + `frame[col].dtype` only."""

        def __init__(self, data: Dict[str, list]) -> None:
            self._data = {k: _Col(v) for k, v in data.items()}

        @property
        def columns(self) -> List[str]:
            return list(self._data.keys())

        def __getitem__(self, key: str) -> "_Col":
            return self._data[key]

    # --- Trajectory frame: 14 cols + engine, all finite (a 2-row "ok" run). ---
    traj_data: Dict[str, list] = {c: [0.0, 1.0] for c in TRAJ_COLUMNS}
    traj_data["engine"] = [ENGINE, ENGINE]
    traj = _ToyFrame(traj_data)
    assert validate_traj_schema(traj, strict=True), "traj schema failed"
    print(f"schema.py self-test: validate_traj_schema OK ({len(traj.columns)} cols)")

    # Missing `engine` must raise.
    traj_bad = _ToyFrame({c: [0.0, 1.0] for c in TRAJ_COLUMNS})
    try:
        validate_traj_schema(traj_bad, strict=True)
        raise AssertionError("expected ValueError for missing 'engine'")
    except ValueError:
        print("schema.py self-test: missing 'engine' correctly raised")

    # --- Summary frame: required + axes; drop the 3 OPTIONAL cols (NaN). ---
    summary_data: Dict[str, list] = {}
    for c in SUMMARY_COLUMNS:
        if c in SUMMARY_OPTIONAL:
            continue  # a bring-up sweep leaves these out — must still validate.
        if SUMMARY_DTYPES[c] == "bool":
            summary_data[c] = [False, False]
        elif SUMMARY_DTYPES[c] == "string":
            summary_data[c] = ["ho" if c == "engine" else "x", "ho" if c == "engine" else "y"]
        else:
            summary_data[c] = [0.0, 1.0]
    summary = _ToyFrame(summary_data)
    assert validate_summary_schema(summary, strict=True), "summary schema failed"
    print(
        f"schema.py self-test: validate_summary_schema OK "
        f"({len(summary.columns)} cols, 3 OPTIONAL absent)"
    )

    # Missing a REQUIRED scalar (sup_e_perp) must raise.
    summary_bad = _ToyFrame({k: v for k, v in summary_data.items() if k != "sup_e_perp"})
    try:
        validate_summary_schema(summary_bad, strict=True)
        raise AssertionError("expected ValueError for missing 'sup_e_perp'")
    except ValueError:
        print("schema.py self-test: missing required 'sup_e_perp' correctly raised")

    print("schema.py self-test PASS (pure-arithmetic; no holoocean)")
