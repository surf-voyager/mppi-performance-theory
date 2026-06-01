"""Grid / LHS sampler for the MC sweeps.

Behaviour:
- The anchor sweep uses a *Cartesian grid* over `(λ, Σ_scale, K, H)` (LHS
  proper deferred to the sweeps with continuous ranges).
- M seeds per grid cell; `seed = seed_master * 10000 + row_idx`
  (deterministic, no reuse).

Total grid size for the anchor sweep: |λ|·|Σ_scale|·|K|·|H|·M = 3·3·3·3·30 = 2430.

Mixed-type axes:
- The sampler accepts axes whose `values:` list mixes scalars (int/float)
  with strings — e.g. a `controller` axis carrying
  ``["P", "LOS", "openloop", "mppi"]``. Each row passes the string
  verbatim into the worker so that ``controller_zoo.get_controller(name)``
  can resolve a fresh controller instance inside the joblib worker
  (NO closures pickled across process boundaries). Numeric types pass
  through unchanged.

This module exposes:
- `enumerate_cartesian(axes)`        — Cartesian product helper.
- `make_grid(config_dict)`           — build full row list from a yaml dict.
- `lhs_grid(axes, n_seeds, seed_master)` — alias of make_grid (LHS hook).

Each output row is a dict whose keys mirror the configured axis names
(anchor sweep: `lambda, Sigma_scale, K, H`; later sweeps add `controller`,
`kappa_h_max`, `u_target`, `V_bar_c`, etc.) plus `seed` + `_row_idx`.
The dispatcher merges these into the anchor base dict before calling
the scenario function.
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List


def enumerate_cartesian(axes: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    """Enumerate the Cartesian product of `axes` as a list of dicts.

    Parameters
    ----------
    axes : dict[str, list]
        Mapping `axis_name -> list of values`. Order is preserved via
        `dict` insertion order (Python 3.7+).

    Returns
    -------
    points : list of dict
        Each dict carries one value per axis. Length = product of the
        per-axis value-list lengths.

    Examples
    --------
    >>> pts = enumerate_cartesian({"a": [1, 2], "b": ["x", "y"]})
    >>> len(pts)
    4
    >>> pts[0]
    {'a': 1, 'b': 'x'}
    """
    keys = list(axes.keys())
    val_lists = [list(axes[k]) for k in keys]
    points: List[Dict[str, Any]] = []
    for combo in itertools.product(*val_lists):
        points.append({k: v for k, v in zip(keys, combo)})
    return points


def make_grid(config_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build the anchor grid (Cartesian × seeds) from a parsed yaml dict.

    Reads `config_dict["sampling"]`:
      - `axes`: `{lambda: {values: [...]}, Sigma_scale: {...}, K: {...}, H: {...}}`
      - `n_seeds_per_grid`: int M
      - `seed_master`: int (used to derive per-row seeds)

    Each row is:
      `{lambda, Sigma_scale, K, H, seed = seed_master*10000 + row_idx, _row_idx}`

    Every row carries an explicit `seed`; the dispatcher constructs
    `np.random.Generator(np.random.PCG64(seed))` and threads it into the
    controller (never None, never reused).

    Parameters
    ----------
    config_dict : dict
        Parsed `stage_01_anchor.yaml` (or equivalent).

    Returns
    -------
    rows : list of dict
        Length = |λ|·|Σ_scale|·|K|·|H|·M. Each dict has keys
        `(lambda, Sigma_scale, K, H, seed, _row_idx)`.

    Raises
    ------
    KeyError
        If `config_dict["sampling"]` is missing required fields.
    """
    sampling = config_dict["sampling"]
    axes_cfg = sampling["axes"]
    n_seeds: int = int(sampling["n_seeds_per_grid"])
    seed_master: int = int(sampling["seed_master"])

    # Resolve {axis_name -> list of values} from the `values:` sub-key
    # (kept verbose in yaml to allow future {min, max, n} ranges).
    #
    # Values may be numeric OR string (e.g. the `controller`
    # axis: ["P", "LOS", "openloop", "mppi"]). We pass each element
    # through unchanged — no float() coercion — so string names survive
    # the grid expansion intact and reach the worker via the row dict.
    axes_vals: Dict[str, List[Any]] = {}
    for ax_name, ax_spec in axes_cfg.items():
        if "values" not in ax_spec:
            raise KeyError(
                f"axis {ax_name!r} missing 'values' (Cartesian grid contract)"
            )
        raw_values = ax_spec["values"]
        if not isinstance(raw_values, (list, tuple)):
            raise TypeError(
                f"axis {ax_name!r} 'values' must be list/tuple, "
                f"got {type(raw_values).__name__}"
            )
        # Identity pass-through: ints/floats/strings all survive verbatim.
        axes_vals[ax_name] = [v for v in raw_values]

    grid_points = enumerate_cartesian(axes_vals)

    rows: List[Dict[str, Any]] = []
    row_idx = 0
    for pt in grid_points:
        for _ in range(n_seeds):
            row = dict(pt)
            # Deterministic per-row seed.
            row["seed"] = int(seed_master * 10000 + row_idx)
            row["_row_idx"] = row_idx
            rows.append(row)
            row_idx += 1
    return rows


def lhs_grid(
    axes: Dict[str, List[Any]],
    n_seeds: int,
    seed_master: int,
) -> List[Dict[str, Any]]:
    """Grid alias matching the `lhs_grid` signature.

    The anchor sweep uses a pure Cartesian product; true
    LHS-over-continuous-axes is deferred to the sweeps where the C2
    bandwidth / coverage probes have continuous knobs. The argument shape
    is preserved so those sweeps can re-use the same
    `make_grid -> dispatcher` flow.

    Parameters
    ----------
    axes : dict[str, list]
        `{axis_name: list of values}` (flat — no `.values` wrapping here).
    n_seeds : int
        Seeds per grid cell.
    seed_master : int
        Seed master (per-row seed = `seed_master * 10000 + row_idx`).

    Returns
    -------
    rows : list of dict
        Same shape as `make_grid` output (`lambda, Sigma_scale, K, H, seed,
        _row_idx`).
    """
    cfg = {
        "sampling": {
            "axes": {k: {"values": v} for k, v in axes.items()},
            "n_seeds_per_grid": n_seeds,
            "seed_master": seed_master,
        }
    }
    return make_grid(cfg)


# ---------------------------------------------------------------------------
# Module __main__ smoke.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from pathlib import Path
    import yaml

    REPO_ROOT = Path(__file__).resolve().parents[2]
    CFG_PATH = REPO_ROOT / "sim_python" / "configs" / "stage_01_anchor.yaml"

    if not CFG_PATH.exists():
        print(f"sampler_lhs.py smoke: config {CFG_PATH} not found; using toy axes.")
        rows = lhs_grid(
            axes={
                "lambda": [0.3, 1.0, 3.0],
                "Sigma_scale": [0.5, 1.0, 2.0],
                "K": [50, 200, 500],
                "H": [10, 20, 40],
            },
            n_seeds=30,
            seed_master=42,
        )
    else:
        with open(CFG_PATH, "r") as f:
            cfg = yaml.safe_load(f)
        rows = make_grid(cfg)

    expected = 3 * 3 * 3 * 3 * 30
    print(f"sampler_lhs.py smoke: {len(rows)} rows (expected {expected})")
    print(f"  first row: {rows[0]}")
    print(f"  last  row: {rows[-1]}")
    # Sanity: seed range matches `seed_master*10000 + (0..N-1)`.
    seeds = [r["seed"] for r in rows]
    assert len(set(seeds)) == len(seeds), "duplicate seeds detected"
    print(f"  seed_min={min(seeds)} seed_max={max(seeds)} unique={len(set(seeds))}")

    # String-axis smoke: the controller axis round-trips intact.
    string_axis_cfg = {
        "sampling": {
            "axes": {
                "controller": {"values": ["P", "LOS", "openloop", "mppi"]},
                "u_target": {"values": [0.8, 1.5]},
            },
            "n_seeds_per_grid": 2,
            "seed_master": 42,
        }
    }
    string_rows = make_grid(string_axis_cfg)
    assert len(string_rows) == 4 * 2 * 2, f"unexpected row count {len(string_rows)}"
    seen_ctrl = sorted({r["controller"] for r in string_rows})
    assert seen_ctrl == ["LOS", "P", "mppi", "openloop"], seen_ctrl
    assert isinstance(string_rows[0]["controller"], str)
    print(
        f"  stage-02 string-axis smoke: {len(string_rows)} rows, "
        f"controllers={seen_ctrl}"
    )
    print("sampler_lhs.py smoke PASS")
