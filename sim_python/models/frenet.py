"""Frenet frame projection and error dynamics for path-following.

Implements the error metric of the MPPI controller (accompanying paper,
Sec. 2.2) using the Frenet error dynamics of the horizontal channel:

```
ė_⊥ = u·sin(e_ψ) − V_c·sin(·)
ė_ψ = r − κ_h(s)·ṡ
ṡ   = (u·cos e_ψ − V_c·cos(·)) / (1 − κ_h·e_⊥)
```

Numerical guard on the denominator:
`(1 − κ_h·e_⊥) < 0.01 → raise FrenetSingularity` (rather than div-by-zero).

The path is supplied as a callable `path(s) → (x, y, ψ_tangent, κ(s))` over
arc-length `s ∈ [0, L]`. `FrenetFrame.project(state_world)` returns the Frenet
coordinates `(s, e_⊥, e_ψ)` via Newton-Raphson on the orthogonality condition
`(p_world − p_path(s))·t_path(s) = 0`, warm-started from the previous `s`
if cached.

This module is part of the reduced-order (Python) simulation.

References
----------
- Accompanying paper, Sec. 2.2: MPPI error metric (Frenet error dynamics,
  horizontal/vertical decoupled).
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np

# Type alias: arc-length s → (x, y, ψ_tangent, κ_signed)
PathCallable = Callable[[float], Tuple[float, float, float, float]]


def _wrap_angle(a: float) -> float:
    """Wrap angle to (-π, π]. Standard SO(2) chart."""
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


class FrenetFrame:
    """Frenet frame over an arc-length-parametrised planar path.

    Implements the horizontal-channel error dynamics (accompanying paper,
    Sec. 2.2). The path is treated as a black-box callable
    `path(s) → (x, y, ψ_tangent, κ_signed)` over `s ∈ [0, L]`.

    Parameters
    ----------
    path_callable : PathCallable
        `s ↦ (x, y, ψ_tangent, κ_signed)`. `κ_signed > 0` for left-turning
        (positive yaw-rate following the curve).
    length : float
        Total path arc-length `L`. Projection clips `s` to `[0, L]`.

    Attributes
    ----------
    length : float
        Path arc-length `L`.
    _s_cache : Optional[float]
        Previous projection's `s`, used as Newton warm-start.
    """

    class FrenetSingularity(RuntimeError):
        """Raised when `(1 − κ_h·e_⊥) < 0.01` in the error dynamics."""

    # Numerical tolerances (module-level, not theory constants).
    _NEWTON_TOL: float = 1e-10
    _NEWTON_MAX_ITER: int = 50
    _SINGULARITY_THRESHOLD: float = 0.01  # error-dynamics denominator guard
    _FD_EPS: float = 1e-6  # finite-difference step for path derivative

    def __init__(self, path_callable: PathCallable, length: float) -> None:
        if length <= 0.0:
            raise ValueError(f"length must be > 0, got {length}")
        self._path: PathCallable = path_callable
        self.length: float = float(length)
        self._s_cache: Optional[float] = None

    # ------------------------------------------------------------------ #
    # Path query                                                          #
    # ------------------------------------------------------------------ #
    def path(self, s: float) -> Tuple[float, float, float, float]:
        """Evaluate path at arc-length `s` (clipped to `[0, L]`).

        Returns
        -------
        (x, y, ψ_tangent, κ_signed) : tuple of float
        """
        s_clipped = float(np.clip(s, 0.0, self.length))
        x, y, psi_t, kappa = self._path(s_clipped)
        return float(x), float(y), float(psi_t), float(kappa)

    # ------------------------------------------------------------------ #
    # Projection: Newton-Raphson on (p_world − p_path(s)) · t_path(s) = 0 #
    # ------------------------------------------------------------------ #
    def project(
        self, state_world: Tuple[float, float, float]
    ) -> Tuple[float, float, float]:
        """Project a world-frame pose to Frenet coordinates.

        Solves Newton-Raphson for `s*` such that the vector from `path(s*)`
        to the vehicle is orthogonal to the path tangent (i.e. the foot of
        perpendicular). Warm-starts from the previous `s` if cached, else
        from `L/2`.

        Parameters
        ----------
        state_world : (x, y, ψ)
            Vehicle world-frame position + heading.

        Returns
        -------
        (s, e_perp, e_psi) : tuple of float
            - `s`: arc-length projection, clipped to `[0, L]`.
            - `e_perp`: signed cross-track error (left-of-path = positive,
              i.e. component along `n_path = R(π/2)·t_path`).
            - `e_psi`: heading error `ψ − ψ_tangent(s)`, wrapped to (-π, π].

        Notes
        -----
        - Sign convention: with `t = (cos ψ_t, sin ψ_t)` and
          `n = (−sin ψ_t, cos ψ_t)`, `e_perp = (p − p_path)·n`.
        - For closed curves, callers should provide a `path_callable` that
          handles `s` wrap-around; this implementation clips to `[0, L]`.

        References
        ----------
        Accompanying paper, Sec. 2.2: Frenet frame definition.
        """
        x_w, y_w, psi_w = float(state_world[0]), float(state_world[1]), float(
            state_world[2]
        )

        # Newton warm-start: previous projection or mid-path.
        s = self._s_cache if self._s_cache is not None else 0.5 * self.length
        s = float(np.clip(s, 0.0, self.length))

        # f(s) = (p_w − p_path(s)) · t_path(s)
        # f'(s) = −|t|² + (p_w − p_path) · t'   with  t' = κ·n  (Frenet–Serret)
        for _ in range(self._NEWTON_MAX_ITER):
            x_p, y_p, psi_t, kappa = self.path(s)
            tx, ty = np.cos(psi_t), np.sin(psi_t)
            nx, ny = -np.sin(psi_t), np.cos(psi_t)
            dx, dy = x_w - x_p, y_w - y_p
            f = dx * tx + dy * ty
            # t' = κ · n  (planar Frenet–Serret), so f' = −1 + (dx,dy)·(κ·n)
            f_prime = -1.0 + kappa * (dx * nx + dy * ny)

            if abs(f_prime) < 1e-14:
                # Degenerate — fall back to small gradient step.
                break

            ds = -f / f_prime
            s_new = float(np.clip(s + ds, 0.0, self.length))
            if abs(s_new - s) < self._NEWTON_TOL:
                s = s_new
                break
            s = s_new

        # Final cross-track + heading error at converged s.
        x_p, y_p, psi_t, _ = self.path(s)
        nx, ny = -np.sin(psi_t), np.cos(psi_t)
        e_perp = (x_w - x_p) * nx + (y_w - y_p) * ny
        e_psi = _wrap_angle(psi_w - psi_t)

        self._s_cache = s
        return float(s), float(e_perp), float(e_psi)

    # ------------------------------------------------------------------ #
    # Error dynamics — accompanying paper, Sec. 2.2                       #
    # ------------------------------------------------------------------ #
    def error_dynamics(
        self,
        state: Tuple[float, float, float, float, float],
        path_s: float,
        V_c: Tuple[float, float] = (0.0, 0.0),
    ) -> Tuple[float, float, float]:
        """Compute Frenet error dynamics (accompanying paper, Sec. 2.2, horizontal).

        Implements the three equations:

        ```
        ė_⊥ = u·sin(e_ψ) − V_c·sin(·)
        ė_ψ = r − κ_h(s)·ṡ
        ṡ   = (u·cos(e_ψ) − V_c·cos(·)) / (1 − κ_h·e_⊥)
        ```

        where `V_c·sin(·)` and `V_c·cos(·)` denote the current velocity
        projected onto the path normal and tangent, respectively.

        Parameters
        ----------
        state : (e_perp, e_psi, u, r, ???)
            Frenet-frame state: cross-track error, heading error, surge
            speed, yaw rate. The 5-tuple matches the project skeleton's
            (e_⊥, e_ψ, u, r, _) state layout; the 5th slot is reserved for
            future use (e.g. vertical channel) and is ignored here.
        path_s : float
            Current arc-length `s`; `κ_h(s)` is queried at this value.
        V_c : (V_cx, V_cy)
            World-frame current vector (default zero — quiescent flow).

        Returns
        -------
        (e_perp_dot, e_psi_dot, s_dot) : tuple of float

        Raises
        ------
        FrenetSingularity
            If `(1 − κ_h·e_⊥) < 0.01` (numerical guard).

        References
        ----------
        Accompanying paper, Sec. 2.2 (error-dynamics equations).
        """
        e_perp, e_psi, u, r = (
            float(state[0]),
            float(state[1]),
            float(state[2]),
            float(state[3]),
        )
        V_cx, V_cy = float(V_c[0]), float(V_c[1])

        _, _, psi_t, kappa_h = self.path(path_s)

        # Project V_c onto path tangent t = (cos ψ_t, sin ψ_t) and normal
        # n = (−sin ψ_t, cos ψ_t). The notation `V_c·sin(·)`
        # denotes the normal component; `V_c·cos(·)` the tangent component.
        Vc_tangent = V_cx * np.cos(psi_t) + V_cy * np.sin(psi_t)
        Vc_normal = -V_cx * np.sin(psi_t) + V_cy * np.cos(psi_t)

        # Singularity guard (error-dynamics denominator).
        denom = 1.0 - kappa_h * e_perp
        if denom < self._SINGULARITY_THRESHOLD:
            raise self.FrenetSingularity(
                f"(1 − κ_h·e_⊥) = {denom:.4f} < {self._SINGULARITY_THRESHOLD} "
                f"at s={path_s:.3f}, κ_h={kappa_h:.4f}, e_⊥={e_perp:.4f}. "
                "Frenet error dynamics singular — vehicle too close to centre "
                "of curvature (accompanying paper, Sec. 2.2)."
            )

        # Accompanying paper, Sec. 2.2 eq. (horizontal channel):
        e_perp_dot = u * np.sin(e_psi) - Vc_normal
        s_dot = (u * np.cos(e_psi) - Vc_tangent) / denom
        e_psi_dot = r - kappa_h * s_dot

        return float(e_perp_dot), float(e_psi_dot), float(s_dot)


# ---------------------------------------------------------------------- #
# Helper: straight path for smoke tests                                  #
# ---------------------------------------------------------------------- #
def straight_path(length: float) -> PathCallable:
    """Return a `path_callable` for a straight path along +x with `y=0`.

    Used in the `__main__` smoke and tests. `ψ_tangent=0`,
    `κ_signed=0` everywhere.

    Parameters
    ----------
    length : float
        Path arc-length `L` (informational only — the callable itself is
        defined for any `s ∈ ℝ`).

    Returns
    -------
    path_callable : PathCallable
        `s ↦ (s, 0.0, 0.0, 0.0)`.
    """
    _ = length  # captured by caller for FrenetFrame(length=...)

    def path(s: float) -> Tuple[float, float, float, float]:
        return (float(s), 0.0, 0.0, 0.0)

    return path


# ---------------------------------------------------------------------- #
# Module __main__ smoke                                                   #
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    # Straight path of length 30 along +x.
    L = 30.0
    frame = FrenetFrame(path_callable=straight_path(L), length=L)

    # Vehicle at (10, 0.001, 0) with u=1.5, r=0 → expect e_⊥≈0.001, s≈10.
    x_w, y_w, psi_w = 10.0, 0.001, 0.0
    u, r = 1.5, 0.0
    s, e_perp, e_psi = frame.project((x_w, y_w, psi_w))

    print(f"[smoke] project((10, 0.001, 0)) → s={s:.9f}, "
          f"e_perp={e_perp:.9f}, e_psi={e_psi:.9e}")
    assert abs(e_perp - 0.001) < 1e-6, f"e_perp expected ≈0.001, got {e_perp}"
    assert abs(s - 10.0) < 1e-6, f"s expected ≈10.0, got {s}"
    assert abs(e_psi) < 1e-9, f"e_psi expected ≈0, got {e_psi}"

    # Error dynamics smoke: straight path → ė_⊥ = u·sin(0) = 0, ṡ = u, ė_ψ = r.
    e_perp_dot, e_psi_dot, s_dot = frame.error_dynamics(
        state=(e_perp, e_psi, u, r, 0.0),
        path_s=s,
        V_c=(0.0, 0.0),
    )
    print(f"[smoke] error_dynamics → ė_⊥={e_perp_dot:.6e}, "
          f"ė_ψ={e_psi_dot:.6e}, ṡ={s_dot:.6f}")
    assert abs(e_perp_dot) < 1e-9, f"ė_⊥ expected ≈0, got {e_perp_dot}"
    assert abs(s_dot - u) < 1e-9, f"ṡ expected ≈{u}, got {s_dot}"
    assert abs(e_psi_dot) < 1e-9, f"ė_ψ expected ≈0, got {e_psi_dot}"

    print("[smoke] PASS — e_perp ≈ 0.001, s ≈ 10.0 (accompanying paper, Sec. 2.2)")
