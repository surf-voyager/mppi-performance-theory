"""Gumbel double-exponential sigmoid for C3 success-rate transition.

The C3 sampling-coverage threshold (accompanying paper, Sec. 3.3): the
C3 success rate near the wall follows

    P_succ(Δ_3) = 1 − exp(−exp(−A · Δ_3 + B))

where

- ``Δ_3 = ½·‖δu*‖²_{Σ⁻¹} − ln K`` (excess Mahalanobis distance over
  the C3 Chernoff budget)
- ``A ≈ 1``, ``B ≈ 0`` at the ``K → ∞`` limit (Gumbel form)

50%-cross derivation: setting ``P_succ = 0.5``,

    exp(−exp(−A·Δ_3* + B)) = 0.5
    −exp(−A·Δ_3* + B) = ln 0.5 = −ln 2
    exp(−A·Δ_3* + B) = ln 2
    −A·Δ_3* + B = ln(ln 2)
    Δ_3* = (B − ln(ln 2)) / A

At ``A = 1``, ``B = 0``:
``Δ_3* = −ln(ln 2) = ln(1 / ln 2) ≈ 0.36651``

(independently verified against a direct PDF cross-check at 0.36651).

This is the headline claim: the non-logistic double-exponential form
distinguishes C3 from generic threshold phenomena (accompanying paper,
Sec. 3.3, with numerics in Sec. 4.2 and figures
``fig_04_log_p_cover_vs_D2`` / ``fig_04_gumbel_sigmoid``).
"""

from __future__ import annotations

import numpy as np


def gumbel_sigmoid(
    Delta_3: float | np.ndarray,
    A: float = 1.0,
    B: float = 0.0,
) -> float | np.ndarray:
    """``P_succ(Δ_3) = 1 − exp(−exp(−A·Δ_3 + B))`` (Gumbel double-exponential).

    Accompanying paper, Sec. 3.3. Returns a scalar when ``Delta_3`` is
    scalar; returns an array when ``Delta_3`` is array-like.

    Args:
        Delta_3: C3 excess Mahalanobis ``½D² − ln K`` (scalar or array).
        A: slope at the 50%-cross (theoretical 1.0 at K → ∞).
        B: offset (theoretical 0.0 at K → ∞).

    Returns:
        ``P_succ ∈ [0, 1]`` same shape as ``Delta_3``.
    """
    Delta_3_arr = np.asarray(Delta_3, dtype=np.float64)
    P = 1.0 - np.exp(-np.exp(-A * Delta_3_arr + B))
    if Delta_3_arr.ndim == 0:
        return float(P)
    return P


def crossing_50_analytic(A: float = 1.0, B: float = 0.0) -> float:
    """``Δ_3`` such that ``P_succ = 0.5``; analytic Gumbel inversion.

    Derivation in module docstring. At default ``A = 1``, ``B = 0``:
    returns ``ln(1 / ln 2) ≈ 0.36651``.

    Args:
        A: slope (1.0 at K → ∞).
        B: offset (0.0 at K → ∞).

    Returns:
        ``Δ_3* = (B − ln(ln 2)) / A``.
    """
    return float((B - np.log(np.log(2.0))) / A)


def finite_K_correction(K: int, B_inf: float = 0.0) -> float:
    """Empirical finite-K bias on the Gumbel ``B`` parameter.

    Finite ``K`` shifts the 50%-cross slightly relative to the
    ``K → ∞`` limit (0.36651) due to:

    - K-sample noise floor on cost weights
    - bias-variance trade-off in the softmax averaging

    Heuristic: ``ΔB ≈ ln(K_target / K)`` with a baseline
    ``K_target = 1000`` (closest empirical to the K → ∞ asymptote).

    Args:
        K: rollout sample count.
        B_inf: asymptotic ``B`` (0.0 at K → ∞).

    Returns:
        ``B_eff`` = ``B_inf + ln(K / K_target)``.
    """
    K_target = 1000
    return float(B_inf + np.log(K / K_target))


if __name__ == "__main__":
    # Smoke 1: 50%-cross sanity
    cross = crossing_50_analytic(A=1.0, B=0.0)
    expected = float(np.log(1.0 / np.log(2.0)))  # ≈ 0.36651
    assert abs(cross - expected) < 1e-12, f"50% cross {cross} != {expected}"
    print(
        f"[smoke] crossing_50_analytic(1, 0) = {cross:.5f} "
        f"(expected ln(1/ln 2) = {expected:.5f})"
    )

    # Smoke 2: P_succ at the analytic 50%-cross
    p_50 = gumbel_sigmoid(expected, A=1.0, B=0.0)
    assert abs(p_50 - 0.5) < 1e-4, (
        f"P_succ({expected:.5f}) should be ≈0.5, got {p_50}"
    )
    print(f"[smoke] P_succ(Δ_3 = {expected:.5f}) = {p_50:.6f} (expected 0.5)")

    # Smoke 3: limits
    p_arr = gumbel_sigmoid(np.array([-10.0, 0.0, 10.0]), A=1.0, B=0.0)
    # Δ_3 = -10: arg of inner exp = +10 → outer exp(-e^10) ≈ 0 → P ≈ 1
    # Δ_3 = 0:   arg = 0 → outer exp(-1) ≈ 0.368 → P ≈ 0.632
    # Δ_3 = 10:  arg = -10 → outer exp(-e^-10) ≈ 1 → P ≈ 0
    assert p_arr[0] > 0.999, f"P_succ(-10) should be ≈1, got {p_arr[0]}"
    assert abs(p_arr[1] - (1.0 - 1.0 / np.e)) < 1e-6, (
        f"P_succ(0) should be 1-1/e ≈ 0.632, got {p_arr[1]}"
    )
    assert p_arr[2] < 1e-3, f"P_succ(10) should be ≈0, got {p_arr[2]}"
    print(
        f"[smoke] limits: P_succ([-10, 0, 10]) = "
        f"[{p_arr[0]:.6f}, {p_arr[1]:.6f}, {p_arr[2]:.6e}]"
    )

    # Smoke 4: finite-K correction heuristic
    B_K200 = finite_K_correction(K=200, B_inf=0.0)
    B_K1000 = finite_K_correction(K=1000, B_inf=0.0)
    print(
        f"[smoke] finite_K_correction: B(K=200) = {B_K200:.4f}, "
        f"B(K=1000) = {B_K1000:.4f}"
    )
    assert abs(B_K1000) < 1e-12, "B(K=K_target=1000) should be 0"
