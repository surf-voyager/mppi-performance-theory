"""Gaussian noise sampler for MPPI rollouts.

Implements the perturbation distribution `δ⁽ᵏ⁾[h] ~ 𝒩(0, Σ)` for
classical free-energy MPPI (accompanying paper, Sec. 2.2). The sampling
channel underlies the C3 coverage analysis (accompanying paper,
Sec. 3.3):

    p_cover ∝ exp( −½ ‖δu*‖²_{Σ⁻¹,H} )           (sampling channel)

Single responsibility: draw a `(K, H, ctrl_dim)` block of zero-mean
Gaussian increments with covariance `Σ` (full or diagonal).
"""

from __future__ import annotations

import numpy as np


def sample_gaussian_noise(
    K: int,
    H: int,
    Sigma: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw K x H zero-mean Gaussian noise vectors with covariance Σ.

    Perturbation distribution `δ⁽ᵏ⁾ ~ 𝒩(0, Σ)` (accompanying paper,
    Sec. 2.2).

    Parameters
    ----------
    K : int
        Number of rollouts.
    H : int
        Horizon length (timesteps per rollout).
    Sigma : np.ndarray
        Covariance. Either a 1-D diagonal vector of shape `(ctrl_dim,)`
        or a full `(ctrl_dim, ctrl_dim)` PSD matrix.
    rng : np.random.Generator
        Explicit numpy Generator (reproducibility; no global seed).

    Returns
    -------
    delta : np.ndarray
        Shape `(K, H, ctrl_dim)`, dtype float64.
    """
    Sigma = np.asarray(Sigma, dtype=np.float64)
    if Sigma.ndim == 1:
        ctrl_dim = Sigma.shape[0]
        std = np.sqrt(Sigma)  # diagonal std-dev
        # Sample standard normals then scale per-axis.
        delta = rng.standard_normal(size=(K, H, ctrl_dim)) * std
    elif Sigma.ndim == 2:
        if Sigma.shape[0] != Sigma.shape[1]:
            raise ValueError(
                f"Sigma must be square (ctrl_dim, ctrl_dim); got {Sigma.shape}"
            )
        ctrl_dim = Sigma.shape[0]
        # Cholesky factor: Σ = L Lᵀ; if x ~ 𝒩(0, I) then L x ~ 𝒩(0, Σ).
        L = np.linalg.cholesky(Sigma)
        z = rng.standard_normal(size=(K, H, ctrl_dim))
        # (K, H, d) @ Lᵀ → (K, H, d)
        delta = z @ L.T
    else:
        raise ValueError(
            f"Sigma must be 1-D (diag) or 2-D (full); got ndim={Sigma.ndim}"
        )
    return delta


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    # Diagonal-Sigma path.
    d = sample_gaussian_noise(K=10, H=10, Sigma=np.array([0.1, 0.5]), rng=rng)
    assert d.shape == (10, 10, 2)
    assert np.all(np.isfinite(d))
    # Empirical std per channel (loose check).
    emp_std = d.std(axis=(0, 1))
    print(f"sampling.py smoke: shape={d.shape}, emp_std={emp_std} (target≈[{np.sqrt(0.1):.3f}, {np.sqrt(0.5):.3f}])")
    # Full-Sigma path.
    Sigma_full = np.array([[0.1, 0.02], [0.02, 0.5]])
    d2 = sample_gaussian_noise(K=10, H=10, Sigma=Sigma_full, rng=rng)
    assert d2.shape == (10, 10, 2)
    print(f"sampling.py smoke: full-Sigma shape={d2.shape}, finite={np.all(np.isfinite(d2))}")
