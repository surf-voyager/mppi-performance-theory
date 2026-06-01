"""
sim_python.analysis.banach_fit — contraction-rate fit for the corridor
fixed point (accompanying paper, Sec. 3.6).

- `fit_contraction_rate(eps_trace, eps_star_estimate=None, refine=False) → (r, log_offset, R²)`
  Linear regression on `log|ε_n − ε*|` vs `n` (iter index). Slope → r = exp(slope).

- Banach criterion: r < 1 ⇒ contraction holds empirically. r ≥ 1 is not a
  theory drift: the Knaster-Tarski pre-fixed-point is the theory anchor, and
  the contraction rate r is reported either way.

Cite
----
Accompanying paper, Sec. 3.6 (corridor fixed point, Knaster-Tarski
pre-fixed-point).
"""

import math
import numpy as np
from typing import Optional, Tuple, Union
from scipy.stats import linregress


def fit_contraction_rate(
    eps_trace: Union[list, np.ndarray],
    eps_star_estimate: Optional[float] = None,
    refine: bool = False,
) -> Tuple[float, float, float]:
    """
    Fit Banach contraction rate r from per-iter ε trace.

    Parameters
    ----------
    eps_trace : list or np.ndarray
        Per-iter ε values, length ≥ 3 (need ≥3 points for meaningful slope).
    eps_star_estimate : float, optional
        Fixed-point estimate. If None, uses `eps_trace[-1]` (last observed).
        Caller may pass a robust median over last few iters for noise reduction.
    refine : bool, default False
        If True, iterates: rerun fit with eps_star = exp(intercept) + eps_trace[-1]
        for 1-2 refinements. Useful when eps_trace[-1] is itself noisy.

    Returns
    -------
    r : float
        Contraction rate = exp(slope). r < 1 ⇒ Banach contraction empirically holds.
        NaN if len(eps_trace) < 3 or all residuals are 0 (degenerate).
    log_offset : float
        Intercept = log|ε_0 − ε*|. Useful for diagnostic plot.
    R2 : float
        Linregress R² of the log-linear fit. Higher = cleaner geometric decay.

    Smoke
    -----
    Synthetic [1.0, 0.5, 0.25, 0.125, 0.0625] → r ≈ 0.5 (Δ<0.02)
    """
    arr = np.asarray(eps_trace, dtype=float)
    n = len(arr)
    if n < 3:
        return float('nan'), float('nan'), float('nan')

    if eps_star_estimate is None:
        eps_star = float(arr[-1])
    else:
        eps_star = float(eps_star_estimate)

    # Compute residuals; guard against zero (which would give log(0) = -inf)
    residuals = np.abs(arr - eps_star)
    # Drop the last entry if it's the eps_star itself (residual=0 by construction)
    if residuals[-1] < 1e-12:
        residuals = residuals[:-1]
        n_fit = len(residuals)
    else:
        n_fit = n

    if n_fit < 3:
        return float('nan'), float('nan'), float('nan')

    # Mask out any remaining zeros (defensive)
    mask = residuals > 1e-12
    if mask.sum() < 3:
        return float('nan'), float('nan'), float('nan')

    iters = np.arange(n_fit)[mask]
    log_res = np.log(residuals[mask])

    result = linregress(iters, log_res)
    slope = float(result.slope)
    intercept = float(result.intercept)
    r2 = float(result.rvalue ** 2)

    r = float(math.exp(slope))

    if refine and r < 1.0:
        # 1-step refinement: eps_star = exp(intercept) decays to eps_trace[-1] asymptote
        # Add a small correction
        eps_star_new = float(arr[-1]) + math.exp(intercept) * (r ** n_fit)
        if abs(eps_star_new - eps_star) / max(abs(eps_star), 1e-6) > 0.01:
            # Recurse one level
            return fit_contraction_rate(eps_trace, eps_star_new, refine=False)

    return r, intercept, r2


def fit_contraction_summary(
    eps_trace: Union[list, np.ndarray],
    eps_star_estimate: Optional[float] = None,
) -> dict:
    """
    Higher-level summary: returns dict with r, R², n_iters, banach_holds, eps_star.
    Convenience wrapper for reporting.
    """
    r, log_offset, r2 = fit_contraction_rate(eps_trace, eps_star_estimate)
    return {
        "r": r,
        "log_offset": log_offset,
        "R2": r2,
        "n_iters": int(len(eps_trace)),
        "banach_holds": bool(not math.isnan(r) and 0.0 < r < 1.0),
        "eps_star": float(eps_star_estimate if eps_star_estimate is not None else eps_trace[-1]),
    }


if __name__ == "__main__":
    # Smoke 1: synthetic geometric decay r=0.5
    trace = [1.0, 0.5, 0.25, 0.125, 0.0625]
    r, intercept, r2 = fit_contraction_rate(trace, eps_star_estimate=0.0)
    print(f"smoke 1 (synthetic r=0.5):")
    print(f"  fitted r = {r:.4f}, R² = {r2:.4f}")
    assert abs(r - 0.5) < 0.02, f"r = {r}, expected ≈ 0.5"
    assert r2 > 0.99, f"R² = {r2}, expected near 1.0"

    # Smoke 2: synthetic r=0.3
    trace2 = [1.0, 0.3, 0.09, 0.027, 0.0081]
    r2_, _, r2score2 = fit_contraction_rate(trace2, eps_star_estimate=0.0)
    print(f"smoke 2 (synthetic r=0.3):")
    print(f"  fitted r = {r2_:.4f}, R² = {r2score2:.4f}")
    assert abs(r2_ - 0.3) < 0.02, f"r = {r2_}, expected ≈ 0.3"

    # Smoke 3: oscillating trace → r > 1 or NaN
    trace3 = [1.0, 1.2, 0.9, 1.1, 0.95, 1.05]
    r3, _, r2score3 = fit_contraction_rate(trace3, eps_star_estimate=1.0)
    print(f"smoke 3 (oscillating):")
    print(f"  fitted r = {r3:.4f}, R² = {r2score3:.4f}")
    # No strict assertion — just verify it runs without exception

    # Smoke 4: short trace → NaN
    short = [1.0, 0.5]
    r4, _, _ = fit_contraction_rate(short)
    print(f"smoke 4 (short n=2): r = {r4}")
    assert math.isnan(r4), "expected NaN for n < 3"

    # Smoke 5: contraction summary
    summary = fit_contraction_summary(trace, eps_star_estimate=0.0)
    print(f"smoke 5 (summary):")
    print(f"  {summary}")
    assert summary["banach_holds"] is True

    print("\n--- banach_fit smokes PASS ---")
