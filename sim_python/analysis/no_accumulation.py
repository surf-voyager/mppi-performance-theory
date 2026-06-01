"""
sim_python.analysis.no_accumulation — N8 geometric-series helpers
(accompanying paper, Sec. 3.5).

Helpers:
- `geometric_series_sum(N, decay=3.0)`: numerical Σ_{k=0}^{N-1} exp(-decay·k)
- `decay_3_bound()`: closed-form 1/(1−exp(-3)) ≈ 1.05245 (N→∞ limit)

These quantities anchor the no-accumulation result: the homochiral N8
asymptote 1.052, the homochiral N=50 ratio ∈ [1.0, 1.10], and the
closed-form ↔ N=20 numeric agreement Δ<1e-3.

Cite
----
Accompanying paper, Sec. 3.5 (no-accumulation, N8).
"""

import math
import numpy as np
from typing import Union


def geometric_series_sum(N: int, decay: float = 3.0) -> float:
    """
    Numerical geometric series sum Σ_{k=0}^{N-1} exp(-decay·k).

    Parameters
    ----------
    N : int
        Number of terms (N=∞ approached by `decay_3_bound`).
    decay : float, default 3.0
        Exponential decay rate per term. Default 3.0 (accompanying paper,
        Sec. 3.5: 1/(1−exp(-3)) ≈ 1.05245 = N8 homochiral asymptote).

    Returns
    -------
    float — exact numerical sum.

    Smoke
    -----
    N=20 decay=3.0 → 1.0524... (within 1e-4 of analytic 1/(1−e⁻³))
    """
    k = np.arange(int(N))
    return float(np.sum(np.exp(-float(decay) * k)))


def decay_3_bound() -> float:
    """
    Analytic N→∞ limit of geometric_series_sum with decay=3.

    Returns
    -------
    float — `1/(1 − exp(-3)) ≈ 1.05245`

    Cite
    ----
    Accompanying paper, Sec. 3.5 (N8 homochiral asymptote).
    """
    return 1.0 / (1.0 - math.exp(-3.0))


def decay_lambda_bound(lambda_decay: float) -> float:
    """
    Generic N→∞ limit `1/(1 − exp(-λ))` for arbitrary decay rate λ.

    Used by the byte-identical recompute check and the sensitivity sweep.
    """
    return 1.0 / (1.0 - math.exp(-float(lambda_decay)))


if __name__ == "__main__":
    # Smoke 1: N=20 numerical converges to analytic within 1e-4
    num_20 = geometric_series_sum(20, decay=3.0)
    ana = decay_3_bound()
    diff = abs(num_20 - ana)
    print(f"smoke 1: geometric_series_sum(20, 3) = {num_20:.7f}")
    print(f"         decay_3_bound()           = {ana:.7f}")
    print(f"         |diff|                    = {diff:.2e}")
    assert diff < 1e-4, f"N=20 numeric vs analytic Δ={diff:.2e} > 1e-4"

    # Smoke 2: decay_3_bound matches expected 1.05245
    assert abs(ana - 1.05245) < 1e-4, f"decay_3_bound() = {ana}, expected ≈ 1.05245"

    # Smoke 3: N=50 numerical even tighter
    num_50 = geometric_series_sum(50, decay=3.0)
    assert abs(num_50 - ana) < 1e-9, f"N=50 should match analytic essentially exactly"
    print(f"smoke 3: N=50 vs ∞: |diff| = {abs(num_50 - ana):.2e}")

    # Smoke 4: generic decay_lambda_bound consistency
    assert abs(decay_lambda_bound(3.0) - decay_3_bound()) < 1e-12, "lambda_bound(3) must equal decay_3_bound"

    # Smoke 5: decay=1.0 case for sanity
    ana_1 = 1.0 / (1.0 - math.exp(-1.0))
    num_30_1 = geometric_series_sum(30, decay=1.0)
    print(f"smoke 5: decay=1.0 N=30 = {num_30_1:.4f}, analytic = {ana_1:.4f}")

    print("\n--- no_accumulation smokes PASS ---")
