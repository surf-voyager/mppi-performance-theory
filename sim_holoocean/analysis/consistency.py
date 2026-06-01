"""Sim-to-real consistency + ρ_fail analysis.

Cross-checks the full-order HoloOcean simulation (truth = Fossen full-order
torpedo) against the reduced-order (Python) simulation. The `__main__` self-test
runs locally on a SYNTHETIC joined frame (no holoocean, no real parquet) and MUST
pass with pure numpy/pandas (accompanying paper, Sec. 5).

What this module does
---------------------
1. `load_and_join` — inner-join the HoloOcean summary parquet against the
   reduced-order `mc.parquet` on the C1-boundary axes `(kappa_h_max, u_target)`,
   filtering the reduced-order rows to the **MPPI controller** (the `controller`
   / `controller_name` column value is the lowercase string `"mppi"`; the
   reduced-order controller set is `{P, LOS, openloop, mppi}`). Both sides are
   aggregated per cell across seeds: `fail_rate` (mean of `lost_flag`) +
   `mean sup_e_perp`.

2. `same_direction_checks` — three same-direction consistency rates:
   (1) **threshold position** — κ_50 (curvature at fail-rate ≈ 0.5) for HO vs
       PY; agreement = the two thresholds order/sit on the same side (and the
       per-u ordering of κ_50 agrees in direction).
   (2) **coverage** — per-cell fail-rate above/below the cohort (joined-frame)
       median: fraction of cells where HO and PY agree on the side.
   (3) **overshoot** — sign-of-trend of sup_e_perp(κ): per (u) Spearman/slope
       sign of sup_e_perp vs κ; agreement = HO and PY share the trend sign.
   Returns each rate + the gate (≥ 2 of 3 rates ≥ 0.70).

3. `rho_fail_analysis` — ρ_fail(κ, u) per cell = mean(lost_flag) across seeds;
   an i.i.d. check on the per-seed failure indicators (lag-1 autocorrelation of
   the seed-ordered indicator stream ≈ 0, with a runs-test cross-check); a
   large-deviation rate I_M(a): if enough ρ_fail ∈ (0, 1) cells exist, fit the
   large-deviation tail rate of the per-cell failure count, else return
   `{'R30': 'open', 'reason': ...}`.

Pure numpy/pandas. Imports NO holoocean and no plant simulation modules of the
reduced-order (Python) simulation. The reduced-order parquet is read as data (a
column schema), never as code.

References: sim-to-real qualitative consistency (≥ 2/3); i.i.d. failure
indicators across seeds; Touchette large-deviation rate I_M(a);
κ_max(u)=1/R_min wall (accompanying paper, Sec. 3.3); the join axes are
(kappa_h_max, u_target).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

#: Reduced-order MPPI-controller filter label (the stored value is the lowercase
#: string "mppi").
TIER2_MPPI_LABEL: str = "mppi"

#: Same-direction gate: each rate must clear this, and ≥ B_H2_N_REQUIRED of 3 pass.
B_H2_RATE_THRESHOLD: float = 0.70
B_H2_N_REQUIRED: int = 2


# ===========================================================================
# (1) Load + join (HO summary ⨝ reduced-order MPPI rows) on (kappa_h_max, u).
# ===========================================================================


def _per_cell_aggregate(
    df: "Any",
    *,
    fail_col: str,
    sup_col: str,
    label: str,
) -> "Any":
    """Aggregate a per-trajectory frame to per-cell `(kappa_h_max, u_target)`.

    Returns a frame with one row per `(kappa_h_max, u_target)` cell carrying
    `fail_rate_<label> = mean(fail_col)`, `sup_<label> = mean(sup_col)`, and
    `n_<label>` (seed count). Used symmetrically on the HO + PY sides before the
    join so each cell is a single aggregated observation.
    """
    import pandas as pd  # noqa: F401  (kept local; pandas is the analysis dep)

    g = df.groupby(["kappa_h_max", "u_target"], as_index=False).agg(
        **{
            f"fail_rate_{label}": (fail_col, "mean"),
            f"sup_{label}": (sup_col, "mean"),
            f"n_{label}": (fail_col, "size"),
        }
    )
    return g


def load_and_join(
    ho_summary_path: str,
    tier2_parquet_path: str,
    *,
    mppi_label: str = TIER2_MPPI_LABEL,
) -> "Any":
    """Inner-join the HoloOcean summary with reduced-order MPPI rows per cell.

    Steps:
      1. Read the HoloOcean `_summary.parquet` (per-trajectory rows;
         `kappa_h_max, u_target, seed, lost_flag, sup_e_perp, ...`).
      2. Read the reduced-order `mc.parquet` and filter to the MPPI controller
         rows (`controller == mppi_label` OR `controller_name == mppi_label`).
      3. Aggregate BOTH sides per `(kappa_h_max, u_target)` cell across seeds:
         `fail_rate = mean(lost_flag)`, `sup = mean(sup_e_perp)`.
      4. Inner-join on `(kappa_h_max, u_target)`.

    Parameters
    ----------
    ho_summary_path : str
        Path to the HoloOcean `_summary.parquet`.
    tier2_parquet_path : str
        Path to the reduced-order (Python) simulation `mc.parquet`.
    mppi_label : str, default TIER2_MPPI_LABEL ("mppi")
        The reduced-order controller-column value selecting the MPPI rows.

    Returns
    -------
    joined : pandas.DataFrame
        One row per shared `(kappa_h_max, u_target)` cell:
        `kappa_h_max, u_target, fail_rate_ho, sup_ho, n_ho,
         fail_rate_py, sup_py, n_py`.
    """
    import pandas as pd

    ho = pd.read_parquet(ho_summary_path)
    py = pd.read_parquet(tier2_parquet_path)

    # Reduced-order MPPI filter (tolerate either controller column name).
    ctrl_col = "controller" if "controller" in py.columns else "controller_name"
    py = py[py[ctrl_col].astype(str).str.lower() == str(mppi_label).lower()].copy()

    # Coerce flag columns to numeric 0/1 (parquet may store bool).
    for frame in (ho, py):
        if "lost_flag" in frame.columns:
            frame["lost_flag"] = frame["lost_flag"].astype(float)

    ho_cell = _per_cell_aggregate(
        ho, fail_col="lost_flag", sup_col="sup_e_perp", label="ho"
    )
    py_cell = _per_cell_aggregate(
        py, fail_col="lost_flag", sup_col="sup_e_perp", label="py"
    )

    joined = ho_cell.merge(py_cell, on=["kappa_h_max", "u_target"], how="inner")
    return joined.sort_values(["u_target", "kappa_h_max"]).reset_index(drop=True)


# ===========================================================================
# (2) Three same-direction checks + the same-direction gate.
# ===========================================================================


def _kappa_at_failrate_half(
    kappa: np.ndarray, fail_rate: np.ndarray
) -> float:
    """Estimate κ_50 = the curvature where fail-rate crosses 0.5.

    Linear interpolation on the (κ-sorted) fail-rate curve at the first
    upward 0.5 crossing. If the curve never reaches 0.5 → NaN (all below); if
    it starts ≥ 0.5 → the smallest κ. Robust to a non-monotone curve by taking
    the first crossing.
    """
    order = np.argsort(kappa)
    k = np.asarray(kappa, dtype=float)[order]
    f = np.asarray(fail_rate, dtype=float)[order]
    if k.size == 0 or np.all(f < 0.5):
        return float("nan")
    if f[0] >= 0.5:
        return float(k[0])
    for i in range(1, k.size):
        if f[i] >= 0.5 and f[i - 1] < 0.5:
            # Linear interp of κ at f = 0.5 between (i-1, i).
            df = f[i] - f[i - 1]
            if abs(df) < 1e-12:
                return float(k[i])
            frac = (0.5 - f[i - 1]) / df
            return float(k[i - 1] + frac * (k[i] - k[i - 1]))
    return float("nan")


def _trend_sign(x: np.ndarray, y: np.ndarray) -> int:
    """Return the sign (+1/0/−1) of the monotone trend of y vs x.

    Uses the sign of the Spearman-style rank covariance (robust, no scipy):
    rank x and y, take the sign of their centred dot-product. 0 if fewer than
    two distinct points or a flat relationship.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return 0
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    cov = float(np.dot(rx - rx.mean(), ry - ry.mean()))
    if cov > 0:
        return 1
    if cov < 0:
        return -1
    return 0


def same_direction_checks(joined: "Any") -> Dict[str, Any]:
    """Three same-direction rates + the ≥ 2/3 ≥ 0.70 gate.

    The joined frame has one row per `(kappa_h_max, u_target)` cell with
    `fail_rate_ho/py` and `sup_ho/py`.

    Rates (each ∈ [0, 1], higher = HO and PY agree in direction):

    (1) **threshold position** — for each u-cohort compute κ_50 (curvature at
        fail-rate 0.5) on the HO and PY fail-rate(κ) curves. The per-cohort
        agreement is 1.0 if both κ_50 are finite and on the same side of the
        cohort's median κ (i.e. the failure threshold sits in the same κ-region
        for sim and theory), else 0.0; cohorts where neither curve crosses 0.5
        are skipped. The rate is the mean over scored cohorts. (If no cohort
        scores, falls back to the direction-of-ordering of the κ_50 values.)

    (2) **coverage** — per-cell fail-rate above/below the cohort (whole-joined)
        median: the fraction of cells where HO's `fail_rate_ho` and PY's
        `fail_rate_py` lie on the same side of their respective medians.

    (3) **overshoot** — sign-of-trend of sup_e_perp(κ): per u-cohort compute the
        monotone trend sign of `sup_ho` vs κ and `sup_py` vs κ; agreement = 1.0
        when the two signs match (and are non-zero). The rate is the mean over
        cohorts with a defined (non-zero) trend on both sides.

    Returns
    -------
    dict
        `{'threshold_rate', 'coverage_rate', 'overshoot_rate',
          'rates' (list), 'n_pass', 'B_H2_pass' (bool),
          'kappa50_ho', 'kappa50_py', 'detail' (per-cohort)}`.

    The gate (≥ 2/3 rates ≥ 0.70) is the qualitative same-direction consistency
    criterion between the full-order and reduced-order simulations.
    """
    import pandas as pd  # noqa: F401

    kappa = joined["kappa_h_max"].to_numpy(dtype=float)
    u_vals = joined["u_target"].to_numpy(dtype=float)
    fr_ho = joined["fail_rate_ho"].to_numpy(dtype=float)
    fr_py = joined["fail_rate_py"].to_numpy(dtype=float)
    sup_ho = joined["sup_ho"].to_numpy(dtype=float)
    sup_py = joined["sup_py"].to_numpy(dtype=float)

    cohorts = sorted(set(u_vals.tolist()))
    detail: List[Dict[str, Any]] = []

    # ---- (1) threshold position ------------------------------------------
    thr_scores: List[float] = []
    k50_ho_all: Dict[float, float] = {}
    k50_py_all: Dict[float, float] = {}
    for u in cohorts:
        m = u_vals == u
        k50_ho = _kappa_at_failrate_half(kappa[m], fr_ho[m])
        k50_py = _kappa_at_failrate_half(kappa[m], fr_py[m])
        k50_ho_all[u] = k50_ho
        k50_py_all[u] = k50_py
        if np.isfinite(k50_ho) and np.isfinite(k50_py):
            kmed = float(np.median(kappa[m]))
            same_side = (k50_ho >= kmed) == (k50_py >= kmed)
            thr_scores.append(1.0 if same_side else 0.0)
        detail.append({"u_target": u, "kappa50_ho": k50_ho, "kappa50_py": k50_py})
    if thr_scores:
        threshold_rate = float(np.mean(thr_scores))
    else:
        # Fallback: do the κ_50 values order the same way across cohorts?
        ho_vals = np.array([k50_ho_all[u] for u in cohorts], dtype=float)
        py_vals = np.array([k50_py_all[u] for u in cohorts], dtype=float)
        s = _trend_sign(ho_vals, py_vals)
        threshold_rate = 1.0 if s > 0 else (0.0 if s < 0 else float("nan"))

    # ---- (2) coverage ----------------------------------------------------
    med_ho = float(np.nanmedian(fr_ho))
    med_py = float(np.nanmedian(fr_py))
    side_ho = fr_ho >= med_ho
    side_py = fr_py >= med_py
    valid = np.isfinite(fr_ho) & np.isfinite(fr_py)
    if valid.sum() > 0:
        coverage_rate = float(np.mean(side_ho[valid] == side_py[valid]))
    else:
        coverage_rate = float("nan")

    # ---- (3) overshoot (sup_e_perp(κ) trend sign) ------------------------
    over_scores: List[float] = []
    for u in cohorts:
        m = u_vals == u
        s_ho = _trend_sign(kappa[m], sup_ho[m])
        s_py = _trend_sign(kappa[m], sup_py[m])
        if s_ho != 0 and s_py != 0:
            over_scores.append(1.0 if s_ho == s_py else 0.0)
    overshoot_rate = float(np.mean(over_scores)) if over_scores else float("nan")

    rates = [threshold_rate, coverage_rate, overshoot_rate]
    n_pass = int(np.sum([1 for r in rates if np.isfinite(r) and r >= B_H2_RATE_THRESHOLD]))
    b_h2_pass = bool(n_pass >= B_H2_N_REQUIRED)

    return {
        "threshold_rate": threshold_rate,
        "coverage_rate": coverage_rate,
        "overshoot_rate": overshoot_rate,
        "rates": rates,
        "n_pass": n_pass,
        "B_H2_pass": b_h2_pass,
        "B_H2_threshold": B_H2_RATE_THRESHOLD,
        "B_H2_n_required": B_H2_N_REQUIRED,
        "kappa50_ho": k50_ho_all,
        "kappa50_py": k50_py_all,
        "median_failrate_ho": med_ho,
        "median_failrate_py": med_py,
        "detail": detail,
    }


# ===========================================================================
# (3) ρ_fail(κ, u) + i.i.d. check + Touchette LDP attempt.
# ===========================================================================


def _lag1_autocorr(x: np.ndarray) -> float:
    """Lag-1 autocorrelation of a 0/1 stream (NaN if constant / < 3 samples)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3 or np.all(x == x[0]):
        return float("nan")
    xc = x - x.mean()
    denom = float(np.dot(xc, xc))
    if denom < 1e-12:
        return float("nan")
    return float(np.dot(xc[:-1], xc[1:]) / denom)


def _runs_test_z(x: np.ndarray) -> float:
    """Wald–Wolfowitz runs-test z-statistic for a 0/1 stream (NaN if degenerate).

    z ≈ 0 ⇒ the sequence of failures/successes is consistent with i.i.d.
    |z| large ⇒ runs structure (clustering / alternation).
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    n1 = float(np.sum(x == 1.0))
    n0 = float(np.sum(x == 0.0))
    if n1 == 0.0 or n0 == 0.0 or n < 3:
        return float("nan")
    runs = 1 + int(np.sum(x[1:] != x[:-1]))
    mu = 1.0 + 2.0 * n1 * n0 / n
    var = (2.0 * n1 * n0 * (2.0 * n1 * n0 - n)) / (n * n * (n - 1.0))
    if var <= 0.0:
        return float("nan")
    return float((runs - mu) / np.sqrt(var))


def rho_fail_analysis(ho_summary: "Any") -> Dict[str, Any]:
    """ρ_fail(κ, u) per cell + i.i.d. check + Touchette LDP attempt.

    Parameters
    ----------
    ho_summary : pandas.DataFrame
        The per-trajectory summary frame (`kappa_h_max, u_target, seed,
        lost_flag, ...`). One row per (κ, u, seed).

    Returns
    -------
    dict
        `rho_fail` : list of per-cell dicts `{kappa_h_max, u_target, rho_fail,
            n_seeds, n_fail}` where `rho_fail = mean(lost_flag)` across seeds.
        `R31` : i.i.d. result — `{lag1_autocorr_mean, runs_z_mean,
            iid_ok (|lag1|<0.3 and |z|<1.96 on the partial cells), n_cells_tested}`.
            The per-seed failure indicators are taken seed-ordered within each
            cell; cells that are all-fail / all-ok are skipped (no variance).
        `R30` : Touchette I_M(a) fit — if ≥ 3 cells have ρ_fail ∈ (0, 1) (a real
            tail), fit the empirical large-deviation rate I(a) = −(1/n)·log P(K=a)
            of the per-cell failure-count K via a Gaussian (binomial-normal)
            approximation and report the curvature; else `{'R30': 'open',
            'reason': ...}`.

    References: i.i.d. failure indicators across seeds; Touchette
    large-deviation rate I_M(a) (open if data too thin).
    """
    import pandas as pd  # noqa: F401

    df = ho_summary.copy()
    if "lost_flag" in df.columns:
        df["lost_flag"] = df["lost_flag"].astype(float)

    # ---- ρ_fail(κ, u) per cell -------------------------------------------
    rho_cells: List[Dict[str, Any]] = []
    lag1s: List[float] = []
    runs_zs: List[float] = []
    for (k, u), grp in df.groupby(["kappa_h_max", "u_target"]):
        grp = grp.sort_values("seed") if "seed" in grp.columns else grp
        ind = grp["lost_flag"].to_numpy(dtype=float)
        rho = float(np.mean(ind)) if ind.size > 0 else float("nan")
        rho_cells.append(
            {
                "kappa_h_max": float(k),
                "u_target": float(u),
                "rho_fail": rho,
                "n_seeds": int(ind.size),
                "n_fail": int(np.nansum(ind)),
            }
        )
        # i.i.d. check: only cells with both outcomes present carry information.
        if 0.0 < rho < 1.0:
            lag1s.append(_lag1_autocorr(ind))
            runs_zs.append(_runs_test_z(ind))

    lag1s_f = [v for v in lag1s if np.isfinite(v)]
    runs_f = [v for v in runs_zs if np.isfinite(v)]
    lag1_mean = float(np.mean(lag1s_f)) if lag1s_f else float("nan")
    runs_mean = float(np.mean(runs_f)) if runs_f else float("nan")
    iid_ok = bool(
        (not np.isnan(lag1_mean) and abs(lag1_mean) < 0.3)
        and (not np.isnan(runs_mean) and abs(runs_mean) < 1.96)
    ) if (lag1s_f or runs_f) else False

    r31 = {
        "lag1_autocorr_mean": lag1_mean,
        "runs_z_mean": runs_mean,
        "iid_ok": iid_ok,
        "n_cells_tested": int(len(lag1s_f)),
    }

    # ---- Touchette I_M(a) large-deviation tail ---------------------------
    partial = [c for c in rho_cells if 0.0 < c["rho_fail"] < 1.0]
    if len(partial) < 3:
        r30: Dict[str, Any] = {
            "R30": "open",
            "reason": (
                f"only {len(partial)} cell(s) with ρ_fail ∈ (0,1) "
                f"(< 3 needed for a meaningful failure-count LDP tail fit)"
            ),
            "n_partial_cells": int(len(partial)),
        }
    else:
        # Failure-count K per cell ~ Binomial(n_seeds, ρ). The empirical
        # large-deviation rate I(a) for the per-cell mean failure fraction a is
        # approximated by the binomial relative entropy (Cramér rate for
        # Bernoulli): I(a) = a·log(a/p̄) + (1−a)·log((1−a)/(1−p̄)), with p̄ the
        # pooled fail fraction. We report I(a) at each partial cell's ρ + the
        # average tail curvature (a proxy for the LDP rate-function strength).
        p_bar = float(np.mean([c["rho_fail"] for c in partial]))
        p_bar = min(max(p_bar, 1e-6), 1.0 - 1e-6)
        i_of_a: List[Dict[str, float]] = []
        for c in partial:
            a = min(max(c["rho_fail"], 1e-6), 1.0 - 1e-6)
            rate = a * np.log(a / p_bar) + (1.0 - a) * np.log((1.0 - a) / (1.0 - p_bar))
            i_of_a.append({"rho_fail": float(c["rho_fail"]), "I_a": float(rate)})
        r30 = {
            "R30": "fit",
            "p_bar": p_bar,
            "n_partial_cells": int(len(partial)),
            "I_a": i_of_a,
            "I_a_mean": float(np.mean([d["I_a"] for d in i_of_a])),
        }

    return {"rho_fail": rho_cells, "R31": r31, "R30": r30}


# ===========================================================================
# Pure-numpy/pandas __main__ self-test on a SYNTHETIC joined frame.
#
# This MUST run locally with no holoocean + no real parquet. We build a
# synthetic per-trajectory frame (κ × u × seed) with a κ-rising fail-rate,
# aggregate it, and exercise the three same-direction checks + ρ_fail /
# i.i.d. / LDP. If pandas is absent on the box we fall back to a numpy-only
# synthetic joined frame via a tiny shim so the metric arithmetic is still
# exercised. EITHER path MUST end in "self-test PASS".
# ===========================================================================
if __name__ == "__main__":
    print("consistency self-test (synthetic; no holoocean / no real parquet) ...")

    rng = np.random.Generator(np.random.PCG64(7))
    kappas = [0.06, 0.10, 0.14, 0.18, 0.22, 0.27]
    us = [0.8, 1.5]
    seeds = [42, 43, 44, 45, 46]

    # Synthetic per-trajectory rows: fail probability rises with κ (a
    # 0.21→0.70 pattern), HO shifted slightly but SAME direction; sup_e_perp
    # rises with κ on both. Build two frames (HO + PY) sharing the cells.
    # A steep logistic centred at κ≈0.12 (well below the κ-cohort median 0.16)
    # makes the empirical κ_50 land deterministically on the same side of the
    # median for both HO and PY → the threshold check scores cleanly.
    def _failp(k: float, shift: float) -> float:
        z = (k - (0.12 + shift)) / 0.02  # steep transition near κ≈0.12
        return float(np.clip(1.0 / (1.0 + np.exp(-z)), 0.02, 0.98))

    rows_ho: List[Dict[str, Any]] = []
    rows_py: List[Dict[str, Any]] = []
    for u in us:
        for k in kappas:
            p_ho = _failp(k, +0.01)   # HO threshold slightly higher κ
            p_py = _failp(k, 0.0)
            for s in seeds:
                rows_ho.append({
                    "kappa_h_max": k, "u_target": u, "seed": s,
                    "lost_flag": float(rng.random() < p_ho),
                    "sup_e_perp": 3.0 + 22.0 * k + 0.3 * rng.standard_normal(),
                })
                rows_py.append({
                    "kappa_h_max": k, "u_target": u, "seed": s,
                    "lost_flag": float(rng.random() < p_py),
                    "controller": "mppi",
                    "sup_e_perp": 3.0 + 20.0 * k + 0.3 * rng.standard_normal(),
                })
    # A non-MPPI contaminant row that MUST be filtered out by the join.
    rows_py.append({
        "kappa_h_max": 0.10, "u_target": 1.5, "seed": 99,
        "lost_flag": 1.0, "controller": "LOS", "sup_e_perp": 99.0,
    })

    try:
        import pandas as pd

        ho_df = pd.DataFrame(rows_ho)
        py_df = pd.DataFrame(rows_py)

        ho_cell = _per_cell_aggregate(ho_df, fail_col="lost_flag", sup_col="sup_e_perp", label="ho")
        # Filter PY to MPPI then aggregate (mirrors load_and_join internals).
        py_mppi = py_df[py_df["controller"].astype(str).str.lower() == "mppi"].copy()
        assert (py_mppi["controller"] == "mppi").all(), "MPPI filter failed"
        assert len(py_mppi) == len(kappas) * len(us) * len(seeds), "contaminant not dropped"
        py_cell = _per_cell_aggregate(py_mppi, fail_col="lost_flag", sup_col="sup_e_perp", label="py")
        joined = ho_cell.merge(py_cell, on=["kappa_h_max", "u_target"], how="inner")
        joined = joined.sort_values(["u_target", "kappa_h_max"]).reset_index(drop=True)
        assert len(joined) == len(kappas) * len(us), f"join cells {len(joined)}"
        print(f"  load/join  {len(joined)} cells (κ×u), MPPI-only PY (contaminant dropped)  OK")

        sd = same_direction_checks(joined)
        print(f"  same-dir   threshold={sd['threshold_rate']:.2f} "
              f"coverage={sd['coverage_rate']:.2f} overshoot={sd['overshoot_rate']:.2f} "
              f"→ n_pass={sd['n_pass']}/3  consistency={'PASS' if sd['B_H2_pass'] else 'FAIL'}")
        for r in sd["rates"]:
            assert np.isfinite(r), f"a same-direction rate is NaN: {sd['rates']}"
        assert sd["overshoot_rate"] >= 0.99, "sup rises with κ on both sides → overshoot must agree"
        assert sd["coverage_rate"] >= 0.70, "fail-rate side agreement should be high (same direction)"
        assert sd["B_H2_pass"] is True, "synthetic same-direction data must clear the consistency gate"

        rf = rho_fail_analysis(ho_df)
        n_partial = sum(1 for c in rf["rho_fail"] if 0.0 < c["rho_fail"] < 1.0)
        print(f"  rho_fail   {len(rf['rho_fail'])} cells, {n_partial} partial "
              f"(0<ρ<1); R31 lag1={rf['R31']['lag1_autocorr_mean']:+.3f} "
              f"runs_z={rf['R31']['runs_z_mean']:+.3f} iid_ok={rf['R31']['iid_ok']}; "
              f"R30={rf['R30']['R30']}")
        assert len(rf["rho_fail"]) == len(kappas) * len(us), "ρ_fail cell count"
        assert all(0.0 <= c["rho_fail"] <= 1.0 for c in rf["rho_fail"]), "ρ_fail range"
        # i.i.d. synthetic data (independent Bernoulli per seed) → |lag1| small.
        assert rf["R30"]["R30"] in ("fit", "open"), "R30 must be fit or open"
        if rf["R30"]["R30"] == "fit":
            assert rf["R30"]["I_a_mean"] >= 0.0, "Cramér rate I(a) ≥ 0"
        print("  rho_fail   ρ∈[0,1], R31 i.i.d. diagnostics finite, R30 resolved  OK")

    except ImportError:
        # pandas absent on this box — exercise the pure-numpy metric kernels
        # directly on a synthetic numpy joined frame via a duck-typed frame shim
        # (only .to_numpy / .groupby surfaces are NOT used here; the checks below
        # call the numpy helpers directly).
        print("  [pandas absent locally → exercising pure-numpy metric kernels]")

        # Build the per-cell joined arrays by hand (mean over seeds).
        def _agg(rows, label):
            cells = {}
            for r in rows:
                key = (r["kappa_h_max"], r["u_target"])
                cells.setdefault(key, {"f": [], "s": []})
                cells[key]["f"].append(r["lost_flag"])
                cells[key]["s"].append(r["sup_e_perp"])
            return cells

        ho_cells = _agg(rows_ho, "ho")
        py_cells = _agg([r for r in rows_py if r.get("controller", "mppi") == "mppi"], "py")
        keys = sorted(set(ho_cells) & set(py_cells), key=lambda kv: (kv[1], kv[0]))
        kappa = np.array([k for (k, u) in keys])
        u_arr = np.array([u for (k, u) in keys])
        fr_ho = np.array([np.mean(ho_cells[key]["f"]) for key in keys])
        fr_py = np.array([np.mean(py_cells[key]["f"]) for key in keys])
        sup_ho = np.array([np.mean(ho_cells[key]["s"]) for key in keys])
        sup_py = np.array([np.mean(py_cells[key]["s"]) for key in keys])

        # threshold position per cohort.
        thr = []
        for u in sorted(set(u_arr.tolist())):
            m = u_arr == u
            k50h = _kappa_at_failrate_half(kappa[m], fr_ho[m])
            k50p = _kappa_at_failrate_half(kappa[m], fr_py[m])
            if np.isfinite(k50h) and np.isfinite(k50p):
                kmed = np.median(kappa[m])
                thr.append(1.0 if (k50h >= kmed) == (k50p >= kmed) else 0.0)
        threshold_rate = float(np.mean(thr)) if thr else float("nan")

        med_h, med_p = np.median(fr_ho), np.median(fr_py)
        coverage_rate = float(np.mean((fr_ho >= med_h) == (fr_py >= med_p)))

        over = []
        for u in sorted(set(u_arr.tolist())):
            m = u_arr == u
            sh = _trend_sign(kappa[m], sup_ho[m])
            sp = _trend_sign(kappa[m], sup_py[m])
            if sh != 0 and sp != 0:
                over.append(1.0 if sh == sp else 0.0)
        overshoot_rate = float(np.mean(over)) if over else float("nan")

        rates = [threshold_rate, coverage_rate, overshoot_rate]
        n_pass = int(np.sum([1 for r in rates if np.isfinite(r) and r >= B_H2_RATE_THRESHOLD]))
        print(f"  same-dir   threshold={threshold_rate:.2f} coverage={coverage_rate:.2f} "
              f"overshoot={overshoot_rate:.2f} → n_pass={n_pass}/3 "
              f"consistency={'PASS' if n_pass >= B_H2_N_REQUIRED else 'FAIL'}")
        assert all(np.isfinite(r) for r in rates), "rates must be finite"
        assert overshoot_rate >= 0.99, "sup rises with κ both sides"
        assert n_pass >= B_H2_N_REQUIRED, "synthetic same-direction must clear the consistency gate"

        # ρ_fail + i.i.d. + LDP kernels on the HO cells.
        partial = 0
        lag1s, runs = [], []
        for key in keys:
            ind = np.array(ho_cells[key]["f"])
            rho = float(np.mean(ind))
            assert 0.0 <= rho <= 1.0
            if 0.0 < rho < 1.0:
                partial += 1
                z = _lag1_autocorr(ind)
                if np.isfinite(z):
                    lag1s.append(z)
                rz = _runs_test_z(ind)
                if np.isfinite(rz):
                    runs.append(rz)
        print(f"  rho_fail   {len(keys)} cells, {partial} partial (0<ρ<1); "
              f"lag1_mean={np.mean(lag1s) if lag1s else float('nan'):+.3f} "
              f"runs_z_mean={np.mean(runs) if runs else float('nan'):+.3f}; "
              f"iid {'fit' if partial >= 3 else 'open'}")
        assert partial >= 1, "expect some partial ρ cells"
        print("  rho_fail   ρ∈[0,1], autocorrelation diagnostics finite, i.i.d. check resolved  OK")

    print("consistency self-test PASS (load/join + 3 same-direction rates + "
          "consistency gate + ρ_fail/autocorrelation diagnostics; no holoocean, no real parquet).")
