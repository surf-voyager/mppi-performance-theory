"""Classical free-energy MPPI controller (accompanying paper, Sec. 2.2).

Implements the receding-horizon MPPI estimator (accompanying paper,
Sec. 2.2):

    Loop each control step:
      1. Draw K perturbations δ⁽ᵏ⁾[h] ~ 𝒩(0, Σ),  k=1..K, h=0..H-1.
      2. Form candidate sequences u⁽ᵏ⁾[h] = ū[h] + δ⁽ᵏ⁾[h]   (warm-start ū).
      3. Roll out K trajectories via injected `dynamics_fn`.
      4. Score each rollout with `cost_fn` (default = Frenet quadratic).
      5. Softmax weights w⁽ᵏ⁾ ∝ exp(−S⁽ᵏ⁾ / λ)   (numerically stable shift).
      6. New nominal ū'[h] = Σ_k w⁽ᵏ⁾ · u⁽ᵏ⁾[h] = ū[h] + Σ_k w⁽ᵏ⁾ · δ⁽ᵏ⁾[h].
      7. Apply first action u_apply = ū'[0]; shift ū' left by one for next call.

The free-energy connection (Williams 2017) and the sampling-coverage
inequality `½‖δu*‖²_{Σ⁻¹} ≤ ln K` that this controller satisfies is the
core C3 result (accompanying paper, Sec. 3.3). This module only provides
the *estimator*; the inequality is checked by the analysis layer.

State conventions, dynamics signature, and cost function are all
injected so the controller is plant-agnostic, allowing reuse across both
the reduced-order (Python) simulation and the full-order HoloOcean
simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from mppi.cost import FrenetQuadraticCost
from mppi.rollout import rollout_K
from mppi.sampling import sample_gaussian_noise

# Type aliases.
DynamicsFn = Callable[[np.ndarray, np.ndarray, float], np.ndarray]
CostFn = Callable[[np.ndarray, Callable], float]
PathFn = Callable[[np.ndarray], "tuple[float, float, float]"]


@dataclass
class MPPIController:
    """Classical free-energy MPPI controller (accompanying paper, Sec. 2.2).

    Parameters
    ----------
    lambda_temperature : float
        Free-energy temperature λ > 0. Smaller λ → sharper softmax
        (risk of mode collapse); larger λ → more uniform averaging.
    Sigma : np.ndarray
        Control-channel covariance, shape `(ctrl_dim, ctrl_dim)` or
        diagonal `(ctrl_dim,)`. Defines the sampling distribution
        `δ ~ 𝒩(0, Σ)`.
    K : int
        Number of rollouts per step.
    H : int
        Prediction horizon (timesteps).
    cost_fn : Callable, optional
        Stage-cost functional `(traj, path) → float`. Default =
        `FrenetQuadraticCost`.
    dynamics_fn : Callable
        Plant step `(state, u, dt) → next_state` (injected).
    dt : float
        Integration timestep [s].
    """

    lambda_temperature: float
    Sigma: np.ndarray
    K: int
    H: int
    dynamics_fn: DynamicsFn
    dt: float
    cost_fn: Optional[CostFn] = None
    # Vectorized rollout dispatch.
    # When True, `dynamics_fn` must accept batched (K, …) inputs and the
    # K-axis is broadcast inside `rollout_K` (single numpy call per H).
    # Default False keeps the scalar K-loop semantics.
    vectorized_rollout: bool = False
    # Internal warm-start nominal sequence ū, shape (H, ctrl_dim).
    _u_nominal: Optional[np.ndarray] = None
    # Cached last per-rollout costs (for diagnostics / analysis).
    last_costs: Optional[np.ndarray] = None
    last_weights: Optional[np.ndarray] = None
    # Probe cache: does cost_fn accept the `u_seq=` kwarg?
    # None → not yet probed; resolved on first __call__.
    _cost_accepts_u_seq: Optional[bool] = None

    def __post_init__(self) -> None:
        self.Sigma = np.asarray(self.Sigma, dtype=np.float64)
        # Resolve ctrl_dim from Sigma shape.
        if self.Sigma.ndim == 1:
            self._ctrl_dim = int(self.Sigma.shape[0])
        elif self.Sigma.ndim == 2:
            self._ctrl_dim = int(self.Sigma.shape[0])
        else:
            raise ValueError(f"Sigma must be 1-D or 2-D; got ndim={self.Sigma.ndim}")
        if self.lambda_temperature <= 0:
            raise ValueError(f"lambda_temperature must be > 0; got {self.lambda_temperature}")
        if self.K < 1 or self.H < 1:
            raise ValueError(f"K and H must be >= 1; got K={self.K}, H={self.H}")
        if self.cost_fn is None:
            self.cost_fn = FrenetQuadraticCost()

    @property
    def ctrl_dim(self) -> int:
        return self._ctrl_dim

    def reset(self) -> None:
        """Clear warm-start nominal (used between independent episodes)."""
        self._u_nominal = None

    def __call__(
        self,
        state: np.ndarray,
        path: PathFn,
        rng: Optional[np.random.Generator] = None,
        u_nominal_prev: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Single MPPI control step → apply first action.

        K-rollouts → softmax → first-action, with the Frenet quadratic
        cost by default (accompanying paper, Sec. 2.2).

        Parameters
        ----------
        state : np.ndarray
            Current state, shape `(state_dim,)`.
        path : Callable
            Frenet projection callable `state → (s, e_⊥, e_ψ)`,
            consumed by `cost_fn`.
        rng : np.random.Generator, optional
            Explicit numpy Generator. If `None`, defaults to a fresh
            `default_rng()` (callers that need reproducibility MUST
            pass their own).
        u_nominal_prev : np.ndarray, optional
            Externally-supplied warm-start sequence `(H, ctrl_dim)`.
            If `None`, uses the controller's internal warm-start
            (zeros on first call, shifted-and-padded otherwise).

        Returns
        -------
        u_apply : np.ndarray
            First action of the updated nominal sequence, shape
            `(ctrl_dim,)`.
        """
        if rng is None:
            rng = np.random.default_rng()
        state = np.asarray(state, dtype=np.float64)

        # ---- (0) Resolve warm-start nominal ū. -----------------------
        if u_nominal_prev is not None:
            u_bar = np.asarray(u_nominal_prev, dtype=np.float64).copy()
            if u_bar.shape != (self.H, self._ctrl_dim):
                raise ValueError(
                    f"u_nominal_prev shape mismatch: expected {(self.H, self._ctrl_dim)}, got {u_bar.shape}"
                )
        elif self._u_nominal is not None:
            u_bar = self._u_nominal.copy()
        else:
            u_bar = np.zeros((self.H, self._ctrl_dim), dtype=np.float64)

        # ---- (1) Sample K x H noise blocks δ⁽ᵏ⁾ ~ 𝒩(0, Σ). ----------
        delta = sample_gaussian_noise(self.K, self.H, self.Sigma, rng)  # (K,H,d)

        # ---- (2) Candidate sequences u⁽ᵏ⁾ = ū + δ⁽ᵏ⁾. ---------------
        u_candidates = u_bar[None, :, :] + delta  # (K, H, ctrl_dim)

        # ---- (3) Roll out K trajectories from `state`. ---------------
        trajs = rollout_K(
            state,
            u_candidates,
            self.dynamics_fn,
            self.dt,
            vectorized=self.vectorized_rollout,
        )  # (K, H+1, n)

        # ---- (4) Score each rollout. ---------------------------------
        # Thread the per-k control sequence `u_candidates[k]` into the
        # cost call so the optional `w_r · r_cmd²` control-effort term
        # can be evaluated. Falls back to the plain `(traj, path)`
        # signature for cost functions that don't accept `u_seq` (e.g.,
        # toy/test costs). Probe once per controller instance; cache the
        # result so the per-K loop incurs no try/except overhead on
        # subsequent calls.
        if self._cost_accepts_u_seq is None:
            try:
                _ = float(self.cost_fn(trajs[0], path, u_seq=u_candidates[0]))
                self._cost_accepts_u_seq = True
            except TypeError:
                self._cost_accepts_u_seq = False
        costs = np.empty(self.K, dtype=np.float64)
        if self._cost_accepts_u_seq:
            for k in range(self.K):
                costs[k] = float(self.cost_fn(trajs[k], path,
                                              u_seq=u_candidates[k]))
        else:
            for k in range(self.K):
                costs[k] = float(self.cost_fn(trajs[k], path))
        # Guard NaN/Inf rollouts: replace with +inf so softmax kills them.
        bad = ~np.isfinite(costs)
        if bad.any():
            costs[bad] = np.inf

        # ---- (5) Numerically stable softmax weights. -----------------
        # Subtract min (the spec says min; equivalent to max-trick with
        # negated score). Use min of finite values to avoid all-zero.
        finite = np.isfinite(costs)
        if not finite.any():
            # All rollouts diverged → fall back to nominal (no update).
            self.last_costs = costs
            self.last_weights = np.full(self.K, 1.0 / self.K)
            u_new = u_bar
        else:
            S_min = costs[finite].min()
            shifted = (costs - S_min) / self.lambda_temperature
            # exp(-shifted); divergent rollouts contribute 0.
            w_unnorm = np.exp(-shifted)
            w_unnorm[~finite] = 0.0
            Z = w_unnorm.sum()
            if Z <= 0 or not np.isfinite(Z):
                weights = np.full(self.K, 1.0 / self.K)
            else:
                weights = w_unnorm / Z
            self.last_costs = costs
            self.last_weights = weights

            # ---- (6) Weighted average → updated nominal. -------------
            # u_new[h] = Σ_k w_k · u_candidates[k, h] = ū[h] + Σ_k w_k δ⁽ᵏ⁾[h].
            # Use the δ form (mathematically equivalent, numerically tighter).
            delta_weighted = np.tensordot(weights, delta, axes=(0, 0))  # (H, d)
            u_new = u_bar + delta_weighted

        # ---- (7) Apply first action; shift warm-start left. ----------
        u_apply = u_new[0].copy()
        # Shift: drop first action, repeat last (standard warm-start).
        u_shifted = np.empty_like(u_new)
        u_shifted[:-1] = u_new[1:]
        u_shifted[-1] = u_new[-1]
        self._u_nominal = u_shifted

        return u_apply


# ---------------------------------------------------------------------------
# Module smoke (estimator end-to-end).
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import time

    # Toy unit-integrator plant:
    #   state = (x, y, ψ, u, r);  state[3] += u_cmd[0]*dt;  state[4] += u_cmd[1]*dt.
    def toy_dynamics(state: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        s_next = state.copy()
        s_next[3] += u[0] * dt
        s_next[4] += u[1] * dt
        # Cheap kinematic update for x/y/ψ so the Frenet cost is non-trivial.
        s_next[0] += s_next[3] * np.cos(s_next[2]) * dt
        s_next[1] += s_next[3] * np.sin(s_next[2]) * dt
        s_next[2] += s_next[4] * dt
        return s_next

    # Straight-line Frenet projector along +x.
    def straight_path(state: np.ndarray) -> "tuple[float, float, float]":
        return float(state[0]), float(state[1]), float(state[2])

    rng = np.random.default_rng(42)
    ctrl = MPPIController(
        lambda_temperature=1.0,
        Sigma=np.array([0.1, 0.5]),  # diagonal (surge_accel, yaw_accel)
        K=10,
        H=10,
        dynamics_fn=toy_dynamics,
        dt=0.05,
        cost_fn=FrenetQuadraticCost(w_e=10.0, w_psi=1.0, w_u=0.1, u_target=1.5),
    )

    state0 = np.array([0.0, 0.05, 0.0, 1.5, 0.0])  # 5 cm cross-track offset

    # Warm-up tick (drop the first call when timing).
    _ = ctrl(state0, straight_path, rng=rng)

    # Timed step.
    t0 = time.perf_counter()
    u_apply = ctrl(state0, straight_path, rng=rng)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    assert u_apply.shape == (2,), f"shape mismatch: {u_apply.shape}"
    assert np.all(np.isfinite(u_apply)), "u_apply has NaN/Inf"

    print(
        f"mppi_controller.py smoke: K=10 H=10 single-step "
        f"shape={u_apply.shape}, u_apply={u_apply}, elapsed={elapsed_ms:.3f} ms"
    )
    print(
        f"  diag: cost min/max/mean={ctrl.last_costs.min():.4f}/"
        f"{ctrl.last_costs.max():.4f}/{ctrl.last_costs.mean():.4f}, "
        f"weight max={ctrl.last_weights.max():.4f} (uniform=0.1)"
    )
    assert elapsed_ms < 100.0, f"single-step latency {elapsed_ms:.2f} ms exceeds 100 ms budget"
