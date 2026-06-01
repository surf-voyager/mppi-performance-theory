"""Mahalanobis distance / squared norm for C3 coverage analysis.

The C3 sampling-coverage analysis (accompanying paper, Sec. 3.3):
``D² = ½ · δuᵀ · Σ⁻¹ · δu`` (Mahalanobis squared norm, unitless when
``δu`` and ``Σ`` are consistent units). The leading 1/2 matches the D²
convention used throughout (Williams 2018 Eq.(11) p.1606 + Touchette
2025 Eq.(15) p.6 Gaussian rate function ``I(s) = (s − μ)² / (2σ²)``).

When ``Σ`` is diagonal, ``D² = ½ · Σᵢ (δu_i² / σ²_i)`` — closed form, cheaper.

This feeds the coverage probe (analytic ``D²`` from the closed-form
``δu*(κ_jump)``) and the Gumbel-crossing probe
(``Δ_3 = D² − ln K``), and supports the large-deviation rate-function
analysis.

Key relations (accompanying paper, Sec. 3.3):

- the double-sided coverage bound
  ``C_low · r^d · exp(−D²/2) ≤ p_cover ≤ C_upp · r^d · exp(−D²/2)``
- the C3 acceptance condition ``½‖δu*‖²_{Σ⁻¹} ≤ ln K``
"""

from __future__ import annotations

import numpy as np


def mahalanobis_squared(delta_u: np.ndarray, Sigma: np.ndarray) -> float:
    """``D² = ½ · δuᵀ · Σ⁻¹ · δu`` (half-norm convention).

    Mahalanobis squared norm (accompanying paper, Sec. 3.3). The leading
    factor 1/2 matches the D² convention used throughout (Touchette 2025
    Eq.(15) p.6 Gaussian rate function).

    Args:
        delta_u: ``(n,)`` control-deviation vector.
        Sigma:   ``(n, n)`` covariance matrix OR ``(n,)`` diagonal vector.

    Returns:
        D²: half-norm squared (>= 0, float).

    Raises:
        ValueError: when ``Sigma`` rank/shape is inconsistent with
            ``delta_u`` length.
    """
    delta_u = np.asarray(delta_u, dtype=np.float64).flatten()
    Sigma = np.asarray(Sigma, dtype=np.float64)
    n = delta_u.shape[0]

    if Sigma.ndim == 1:
        # Diagonal: D² = ½ · Σᵢ (δu_i² / σ²_i)
        if Sigma.shape[0] != n:
            raise ValueError(
                f"diagonal Sigma length {Sigma.shape[0]} != delta_u length {n}"
            )
        return float(0.5 * np.sum(delta_u ** 2 / Sigma))
    elif Sigma.ndim == 2:
        # Full: D² = ½ · δuᵀ Σ⁻¹ δu
        if Sigma.shape != (n, n):
            raise ValueError(
                f"full Sigma shape {Sigma.shape} != ({n}, {n}) for delta_u length {n}"
            )
        Sigma_inv = np.linalg.inv(Sigma)
        return float(0.5 * delta_u @ Sigma_inv @ delta_u)
    else:
        raise ValueError(
            f"Sigma must be 1-D (diagonal) or 2-D (full), got ndim={Sigma.ndim}"
        )


def ball_indicator(sq_distance: np.ndarray, radius_sq: float = 1.0) -> np.ndarray:
    """Mahalanobis-ball indicator: 1 if sq_distance <= radius_sq else 0.

    Parameters
    ----------
    sq_distance : np.ndarray
        Per-sample squared Mahalanobis distances (shape ``(K,)``), as
        returned by ``0.5 * Σ (Δu_k - δu*)ᵀ diag(1/Σ_diag) (Δu_k - δu*)``.
    radius_sq : float, default 1.0
        Squared ball radius. Default ``1.0`` = unit Mahalanobis ball
        (accompanying paper, Sec. 3.3). Smaller values tighten the ball
        so the Laplace prefactor becomes valid in the unit-ball-low-D²
        regime.

    Returns
    -------
    np.ndarray of bool, shape ``(K,)`` — True where sample lies in the ball.

    Notes
    -----
    Coverage-ball indicator (accompanying paper, Sec. 3.3).
    """
    return np.asarray(sq_distance) <= float(radius_sq)


def mahalanobis_H_steps(
    delta_u_seq: np.ndarray,
    Sigma: np.ndarray,
    H: int,
) -> float:
    """Cumulative ``D²`` over ``H`` rollout steps (IID per-step noise).

    Time-horizon ``H`` accumulation (accompanying paper, Sec. 3.2): when
    the per-step noise covariance ``Σ`` is IID across time
    (``Σ_H = Σ ⊗ I_H``), the cumulative Mahalanobis distance is the sum
    of per-step distances. For a single-step deviation broadcast across
    ``H`` steps, ``D²_H = H · D²_per_step``.

    Args:
        delta_u_seq: ``(H, n)`` per-step deviation OR ``(n,)`` single-step
            (broadcast across all ``H`` steps).
        Sigma: per-step covariance ``(n, n)`` full or ``(n,)`` diagonal.
        H: horizon length (number of steps).

    Returns:
        D²_H: cumulative half-norm squared over ``H`` steps.
    """
    delta_u_seq = np.asarray(delta_u_seq, dtype=np.float64)
    if delta_u_seq.ndim == 1:
        # Broadcast single-step across H
        return H * mahalanobis_squared(delta_u_seq, Sigma)
    if delta_u_seq.ndim != 2:
        raise ValueError(
            f"delta_u_seq must be 1-D or 2-D, got ndim={delta_u_seq.ndim}"
        )
    if delta_u_seq.shape[0] != H:
        raise ValueError(
            f"delta_u_seq first dim {delta_u_seq.shape[0]} != H={H}"
        )
    return float(
        sum(mahalanobis_squared(delta_u_seq[h], Sigma) for h in range(H))
    )


if __name__ == "__main__":
    # Smoke: unit example (accompanying paper, Sec. 3.3)
    delta_u = np.array([0.2, 0.5])  # u_cmd shift, r_cmd shift
    Sigma_diag = np.array([0.1, 0.5])  # diagonal Σ
    D2 = mahalanobis_squared(delta_u, Sigma_diag)
    expected = 0.5 * (0.2 ** 2 / 0.1 + 0.5 ** 2 / 0.5)  # 0.5*(0.4+0.5)=0.45
    assert abs(D2 - expected) < 1e-12, f"D²={D2} != {expected}"
    print(
        f"[smoke] D²(δu={delta_u.tolist()}, Σ_diag={Sigma_diag.tolist()}) = "
        f"{D2:.4f}"
    )
    print(f"[smoke] expected = {expected:.4f}, match (within 1e-12)")

    # Smoke: identity Σ → D² = ½‖δu‖²
    D2_id = mahalanobis_squared(np.array([1.0, 0.0]), np.eye(2))
    assert abs(D2_id - 0.5) < 1e-12, f"identity D²={D2_id} != 0.5"
    print(f"[smoke] D²([1,0], I_2) = {D2_id:.4f} (expected 0.5)")

    # Smoke: H-step accumulation (single-step broadcast)
    D2_H = mahalanobis_H_steps(delta_u, Sigma_diag, H=20)
    expected_H = 20 * expected
    assert abs(D2_H - expected_H) < 1e-10, f"H-step D²={D2_H} != {expected_H}"
    print(f"[smoke] D²_H=20 (broadcast) = {D2_H:.4f} (expected {expected_H:.4f})")

    # Smoke: ball_indicator (accompanying paper, Sec. 3.3)
    assert ball_indicator(np.array([0.1, 0.5, 1.5]), 1.0).tolist() == [True, True, False]
    assert ball_indicator(np.array([0.1, 0.5, 1.5]), 0.25).tolist() == [True, False, False]
    print("[smoke] ball_indicator unit-ball + small-ball PASS")
