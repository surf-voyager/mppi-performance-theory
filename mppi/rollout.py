"""K-batch H-horizon rollout for MPPI (accompanying paper, Sec. 2.2).

Given K candidate control sequences `u⁽ᵏ⁾ ∈ ℝ^{H × ctrl_dim}`, a shared
initial state, and an injected plant `dynamics_fn`, produce K trajectories
of shape `(H+1, state_dim)`.

Two dispatch modes are supported:

1. **Scalar (default)** —
   `dynamics_fn(state, u, dt) → next_state`. The K-axis is iterated in
   Python; H-axis is iterated inside.

2. **Vectorized over K** —
   `dynamics_fn(state_K, u_K, dt) → next_state_K` where the leading axis
   carries K candidates. The H-axis is still iterated in Python (the
   plant is non-Markov w.r.t. h only via state; commands are held
   per-h), but each step is a single `(K, state_dim)` numpy call. This
   gives a substantial speedup (typically ≥ 5×) when K is the dominant
   cost (rollout-bound MPPI): the estimator is identical, only the loop
   nesting changes.

The dispatch is selected by the `vectorized: bool = False` kwarg. The
caller (MPPIController) sets it once at construction-time based on
whether the injected plant exposes a batched step.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

DynamicsFn = Callable[[np.ndarray, np.ndarray, float], np.ndarray]


def rollout_K(
    state0: np.ndarray,
    u_seqs: np.ndarray,
    dynamics_fn: DynamicsFn,
    dt: float,
    vectorized: bool = False,
) -> np.ndarray:
    """Roll out K control sequences from a shared initial state.

    K-rollouts loop in the free-energy MPPI estimator (accompanying
    paper, Sec. 2.2). The estimator form is invariant under the
    scalar↔vectorized dispatch.

    Parameters
    ----------
    state0 : np.ndarray
        Initial state, shape `(state_dim,)`.
    u_seqs : np.ndarray
        Control sequences, shape `(K, H, ctrl_dim)`.
    dynamics_fn : Callable
        Plant step. Signature depends on `vectorized`:

        - `vectorized=False` (default): `(state, u, dt) → next_state`
          with `state.shape = (state_dim,)`, `u.shape = (ctrl_dim,)`.
        - `vectorized=True`: `(state_K, u_K, dt) → next_state_K`
          with `state_K.shape = (K, state_dim)`,
          `u_K.shape = (K, ctrl_dim)`.

        Pure function, no side effects.
    dt : float
        Integration timestep [s].
    vectorized : bool, default False
        If True, dispatch the K-batched step path (single `(K, …)`
        numpy call per H). If False, iterate the K-loop in Python.

    Returns
    -------
    trajs : np.ndarray
        Shape `(K, H+1, state_dim)`, dtype float64. `trajs[k, 0]` is
        always `state0`.
    """
    state0 = np.asarray(state0, dtype=np.float64)
    u_seqs = np.asarray(u_seqs, dtype=np.float64)
    if u_seqs.ndim != 3:
        raise ValueError(f"u_seqs must be (K, H, ctrl_dim); got {u_seqs.shape}")
    K, H, _ = u_seqs.shape
    state_dim = state0.shape[0]
    trajs = np.empty((K, H + 1, state_dim), dtype=np.float64)

    if vectorized:
        # ---- Vectorized K-batched path --------------------------------
        # Broadcast state0 across K; iterate only the H-axis in Python.
        # Each `dynamics_fn(state_K, u_K, dt)` call advances all K rollouts
        # by one dt simultaneously.
        state_K = np.broadcast_to(state0, (K, state_dim)).copy()
        trajs[:, 0, :] = state_K
        for h in range(H):
            state_K = np.asarray(
                dynamics_fn(state_K, u_seqs[:, h, :], dt),
                dtype=np.float64,
            )
            if state_K.shape != (K, state_dim):
                raise ValueError(
                    f"vectorized dynamics_fn returned shape {state_K.shape}, "
                    f"expected ({K}, {state_dim})"
                )
            trajs[:, h + 1, :] = state_K
    else:
        # ---- Scalar K-loop path -----------------------------------------
        for k in range(K):
            s = state0.copy()
            trajs[k, 0] = s
            for h in range(H):
                s = np.asarray(dynamics_fn(s, u_seqs[k, h], dt), dtype=np.float64)
                trajs[k, h + 1] = s
    return trajs


if __name__ == "__main__":
    import time

    # Toy unit-integrator dynamics (scalar form).
    def toy_dyn(state: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        s_next = state.copy()
        s_next[3] += u[0] * dt
        s_next[4] += u[1] * dt
        return s_next

    # Toy unit-integrator dynamics (vectorized form, leading K axis).
    def toy_dyn_vec(state_K: np.ndarray, u_K: np.ndarray, dt: float) -> np.ndarray:
        s_next = state_K.copy()
        s_next[:, 3] += u_K[:, 0] * dt
        s_next[:, 4] += u_K[:, 1] * dt
        return s_next

    # --- Scalar path smoke -------------------------------------------------
    K, H = 5, 8
    state0 = np.zeros(5)
    u_seqs = np.ones((K, H, 2)) * 0.1
    trajs = rollout_K(state0, u_seqs, toy_dyn, dt=0.01)
    print(f"rollout.py smoke (scalar): trajs.shape={trajs.shape}, "
          f"finite={np.all(np.isfinite(trajs))}")
    expected = H * 0.1 * 0.01
    print(f"rollout.py smoke (scalar): trajs[0,-1,3]={trajs[0,-1,3]:.6f} "
          f"(expected {expected:.6f})")
    assert abs(trajs[0, -1, 3] - expected) < 1e-9

    # --- Vectorized path smoke + parity check ------------------------------
    trajs_vec = rollout_K(state0, u_seqs, toy_dyn_vec, dt=0.01, vectorized=True)
    print(f"rollout.py smoke (vec):    trajs.shape={trajs_vec.shape}, "
          f"finite={np.all(np.isfinite(trajs_vec))}")
    assert np.allclose(trajs, trajs_vec, atol=1e-15, rtol=1e-15), \
        "vectorized vs scalar mismatch"
    print(f"rollout.py smoke: scalar==vec to 1e-15 ({K=}, {H=})")

    # --- Latency probe at K=500, H=20 --------------------------------------
    K2, H2 = 500, 20
    u_seqs2 = np.ones((K2, H2, 2)) * 0.1

    # Warm-up
    _ = rollout_K(state0, u_seqs2, toy_dyn, dt=0.01, vectorized=False)
    _ = rollout_K(state0, u_seqs2, toy_dyn_vec, dt=0.01, vectorized=True)

    t0 = time.perf_counter()
    for _ in range(5):
        rollout_K(state0, u_seqs2, toy_dyn, dt=0.01, vectorized=False)
    t_scalar_ms = (time.perf_counter() - t0) * 1e3 / 5

    t0 = time.perf_counter()
    for _ in range(5):
        rollout_K(state0, u_seqs2, toy_dyn_vec, dt=0.01, vectorized=True)
    t_vec_ms = (time.perf_counter() - t0) * 1e3 / 5

    print(f"rollout.py latency K={K2} H={H2}: scalar={t_scalar_ms:.2f} ms, "
          f"vec={t_vec_ms:.2f} ms, speedup={t_scalar_ms/t_vec_ms:.1f}x")
