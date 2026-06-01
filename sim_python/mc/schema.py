"""Parquet column schema for the anchor MC sweep.

The single-simulation contract returns:
    `(sup|e_⊥|, collision_flag, lost_flag, coverage_count, δ_onset_emp, Δ₃)`
plus determinism inputs `(Π_path, Θ_MPPI, V̄_c, seed)`.

For the anchor sweep the grid axes `(λ, Σ_scale, K, H)` plus the seed
are flattened to top-level columns; coverage_count / δ_onset_emp / Δ₃ are
*optional* (populated only from scenarios that probe them).

This module exposes:
- `STAGE_01_COLUMNS`     — ordered list of required column names.
- `STAGE_01_OPTIONAL`    — optional columns (no failure if absent).
- `STAGE_01_DTYPES`      — expected pandas dtypes per column.
- `validate_schema(df)`  — strict column / dtype check; raises on missing.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np


# Required columns — set by `scenarios.benign_tracking.simulate_benign`.
STAGE_01_COLUMNS: List[str] = [
    # Grid identifiers (set by dispatcher from the row dict).
    "seed",
    "lambda",
    "Sigma_scale",
    "K",
    "H",
    # Outcome columns.
    "sup_e_perp",
    "median_e_perp_abs",
    "mppi_latency_p50",
    "mppi_latency_p90",
    "mppi_latency_mean",
    "runtime_s",
    "collision_flag",
    "lost_flag",
    "final_x",
    "final_y",
    "final_psi",
    "n_steps",
    "n_nan",
    "mppi_cost_std_mean",
    "anchor_hash",
    "status",
]

# Optional columns — populated only by certain scenarios (e.g. the C1 probe).
STAGE_01_OPTIONAL: List[str] = [
    "coverage_count",
    "delta_onset_emp",
    "Delta_3",
    "last_e_perp",
    "last_e_psi",
]


# Expected dtype categories per column. We check *category* (numeric / bool /
# string) rather than exact dtype because joblib / pandas may upcast e.g.
# int → float64 on a column with NaNs (failure rows).
STAGE_01_DTYPES: Dict[str, str] = {
    "seed": "numeric",
    "lambda": "numeric",
    "Sigma_scale": "numeric",
    "K": "numeric",
    "H": "numeric",
    "sup_e_perp": "numeric",
    "median_e_perp_abs": "numeric",
    "mppi_latency_p50": "numeric",
    "mppi_latency_p90": "numeric",
    "mppi_latency_mean": "numeric",
    "runtime_s": "numeric",
    "collision_flag": "bool",
    "lost_flag": "bool",
    "final_x": "numeric",
    "final_y": "numeric",
    "final_psi": "numeric",
    "n_steps": "numeric",
    "n_nan": "numeric",
    "mppi_cost_std_mean": "numeric",
    "anchor_hash": "string",
    "status": "string",
}


def _dtype_category(dtype) -> str:
    """Map a pandas/numpy dtype to one of {'numeric', 'bool', 'string'}."""
    if dtype == bool or dtype == np.bool_:
        return "bool"
    if np.issubdtype(dtype, np.number):
        return "numeric"
    return "string"


def validate_schema(df, *, strict: bool = True) -> bool:
    """Validate that `df` has the required stage-01 columns and dtypes.

    Parameters
    ----------
    df : pandas.DataFrame
        Candidate MC sweep result table.
    strict : bool, default True
        If True, raise `ValueError` on the first missing column or dtype
        mismatch. If False, return False on any issue.

    Returns
    -------
    ok : bool
        True iff every required column is present with the expected dtype
        category. False (strict=False) or raises (strict=True) otherwise.

    Raises
    ------
    ValueError
        When `strict=True` and any required column is missing or has a
        mismatched dtype category.
    """
    missing = [c for c in STAGE_01_COLUMNS if c not in df.columns]
    if missing:
        msg = f"validate_schema: missing required columns: {missing}"
        if strict:
            raise ValueError(msg)
        return False

    for col, expected_cat in STAGE_01_DTYPES.items():
        actual_cat = _dtype_category(df[col].dtype)
        # Numeric expected: accept bool too (0/1 cast safe).
        if expected_cat == "numeric" and actual_cat == "bool":
            continue
        if actual_cat != expected_cat:
            msg = (
                f"validate_schema: column {col!r} expected {expected_cat} "
                f"dtype, got {actual_cat} ({df[col].dtype})"
            )
            if strict:
                raise ValueError(msg)
            return False

    # NaN policy: rows with status == 'ok' must have finite sup_e_perp +
    # mppi_latency_p90 (a "failed" row is allowed to carry NaNs).
    ok_rows = df[df["status"] == "ok"]
    if len(ok_rows) > 0:
        for col in ("sup_e_perp", "mppi_latency_p90"):
            if not np.isfinite(ok_rows[col]).all():
                msg = (
                    f"validate_schema: status='ok' rows have non-finite "
                    f"values in {col!r}"
                )
                if strict:
                    raise ValueError(msg)
                return False

    return True


# ---------------------------------------------------------------------------
# Module __main__ smoke.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import pandas as pd

    # Build a 2-row toy frame.
    rows = [
        {
            "seed": 420000, "lambda": 1.0, "Sigma_scale": 1.0, "K": 200, "H": 20,
            "sup_e_perp": 0.12, "median_e_perp_abs": 0.05,
            "mppi_latency_p50": 22.0, "mppi_latency_p90": 35.0,
            "mppi_latency_mean": 24.0, "runtime_s": 30.0,
            "collision_flag": False, "lost_flag": False,
            "final_x": 30.0, "final_y": 0.0, "final_psi": 0.0,
            "n_steps": 3000, "n_nan": 0, "mppi_cost_std_mean": 0.5,
            "anchor_hash": "abcdef0123", "status": "ok",
        },
        {
            "seed": 420001, "lambda": 1.0, "Sigma_scale": 1.0, "K": 200, "H": 20,
            "sup_e_perp": float("nan"), "median_e_perp_abs": float("nan"),
            "mppi_latency_p50": float("nan"), "mppi_latency_p90": float("nan"),
            "mppi_latency_mean": float("nan"), "runtime_s": float("nan"),
            "collision_flag": False, "lost_flag": True,
            "final_x": float("nan"), "final_y": float("nan"), "final_psi": float("nan"),
            "n_steps": 0, "n_nan": -1, "mppi_cost_std_mean": float("nan"),
            "anchor_hash": "abcdef0123", "status": "singular",
        },
    ]
    df = pd.DataFrame(rows)
    ok = validate_schema(df, strict=True)
    print(f"schema.py smoke: validate_schema → {ok}  (rows={len(df)})")
    print(f"  columns: {list(df.columns)}")
    assert ok, "schema validation failed"
    print("schema.py smoke PASS")
