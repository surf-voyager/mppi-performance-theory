"""Frenet quadratic stage cost for the MPPI controller.

The cost penalises path-tracking error and control effort along a
rolled-out horizon (accompanying paper, Sec. 2.2):

    cost = Σ_h ( w_e · e_⊥² + w_ψ · e_ψ² + w_u · (u − u_target)²
                 + w_r · r_cmd² )

The `w_r · r_cmd²` term is a quadratic control-effort penalty on the
yaw-rate command channel. It anchors the warm-start nominal so that the
controller's natural shift-and-pad operates without a per-step re-anchor
of `u_nominal`. Setting `w_r = 0` (the default) recovers the pure
tracking-cost form bit-identically.

The cost is evaluated on a rolled-out state trajectory of shape
`(H+1, state_dim)` together with a path callable that supplies the
Frenet projection at each step. The control-cost term penalises
deviation of the commanded forward speed from `u_target`. Control
contribution from the steering channel: when `w_r > 0`, the caller
threads the `u_seq` (shape `(H, ctrl_dim)`) that was rolled out, and
the cost adds `w_r · Σ_h u_seq[h, 1]²` (index 1 = r_cmd per the
`u = [u_cmd, r_cmd]` convention shared by `MPPIController` and
`step_horizontal`).

State convention (consistent with `sim_python.models.auv_3d_decoupled`):
`state = (x, y, ψ, u, r)` for the horizontal channel. Frenet errors are
computed via the injected `path` callable returning `(s, e_⊥, e_ψ)` for
a given world state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np


@dataclass
class FrenetQuadraticCost:
    """Frenet quadratic stage cost (accompanying paper, Sec. 2.2).

    Parameters
    ----------
    w_e : float
        Weight on squared cross-track error e_⊥.
    w_psi : float
        Weight on squared heading error e_ψ.
    w_u : float
        Weight on squared surge deviation (u − u_target).
    w_r : float, default 0.0
        Weight on the squared yaw-rate command r_cmd (quadratic
        control-effort term). When `w_r == 0`, the cost reduces to the
        pure tracking form bit-identically; when `w_r > 0`, the
        `__call__` requires `u_seq` (else raises `ValueError`).
    u_target : float
        Target forward speed [m/s].
    """

    w_e: float = 10.0
    w_psi: float = 1.0
    w_u: float = 0.1
    w_r: float = 0.0
    u_target: float = 1.5

    @classmethod
    def from_dict(cls, cost_w: Dict[str, float]) -> "FrenetQuadraticCost":
        """Build from a `cost_w` dict (forgiving to extra keys)."""
        kwargs = {
            k: cost_w[k]
            for k in ("w_e", "w_psi", "w_u", "w_r", "u_target")
            if k in cost_w
        }
        return cls(**kwargs)

    def __call__(
        self,
        traj: np.ndarray,
        path: Callable[[np.ndarray], "tuple[float, float, float]"],
        u_seq: Optional[np.ndarray] = None,
    ) -> float:
        """Cumulative Frenet quadratic cost over a horizon.

        Parameters
        ----------
        traj : np.ndarray
            Rolled-out state trajectory, shape `(H+1, state_dim)`.
            Columns assumed to follow `(x, y, ψ, u, r, …)`.
        path : Callable
            Frenet projection: `path(state) → (s, e_⊥, e_ψ)`.
        u_seq : np.ndarray, optional
            Rolled-out control sequence, shape `(H, ctrl_dim)`. Index
            1 along the last axis is the yaw-rate command (per the
            shared `u = [u_cmd, r_cmd]` convention). Required when
            `w_r > 0`; ignored when `w_r == 0`.

        Returns
        -------
        cost : float
            Scalar cumulative stage cost across the horizon.

        Raises
        ------
        ValueError
            If `w_r > 0` and `u_seq is None` (the control-effort term
            cannot be computed without u_seq).
        """
        traj = np.asarray(traj, dtype=np.float64)
        if traj.ndim != 2 or traj.shape[0] < 2:
            raise ValueError(f"traj must be (H+1, state_dim) with H>=1; got {traj.shape}")
        total = 0.0
        # Sum stage cost over every state along the rollout (skip initial
        # state to keep the cost shift-invariant w.r.t. the current
        # measurement; equivalent up to a constant).
        for h in range(1, traj.shape[0]):
            s_, e_perp, e_psi = path(traj[h])
            u_h = traj[h, 3] if traj.shape[1] > 3 else 0.0
            total += (
                self.w_e * e_perp * e_perp
                + self.w_psi * e_psi * e_psi
                + self.w_u * (u_h - self.u_target) ** 2
            )

        # Control-effort term on the r_cmd channel. Default w_r=0 → no
        # contribution → bit-identical to the pure tracking cost.
        if self.w_r != 0.0:
            if u_seq is None:
                raise ValueError(
                    "FrenetQuadraticCost: w_r > 0 requires u_seq "
                    "(shape (H, ctrl_dim); index 1 = r_cmd channel)."
                )
            u_seq_arr = np.asarray(u_seq, dtype=np.float64)
            if u_seq_arr.ndim != 2 or u_seq_arr.shape[1] < 2:
                raise ValueError(
                    f"u_seq must be (H, ctrl_dim>=2); got {u_seq_arr.shape}"
                )
            # Σ_h r_cmd_h² ; index 1 = r_cmd per the u = [u_cmd, r_cmd]
            # convention shared with MPPIController / step_horizontal.
            total += self.w_r * float(np.sum(u_seq_arr[:, 1] * u_seq_arr[:, 1]))

        return float(total)


def straight_path_projector(length: float = 30.0) -> Callable[[np.ndarray], "tuple[float, float, float]"]:
    """Toy projector: path = positive x-axis from `s=0` to `s=length`.

    For the module self-test and the straight-line scenario. The full
    Frenet projection lives in `sim_python.models.frenet`.
    """

    def _project(state: np.ndarray) -> "tuple[float, float, float]":
        x, y = float(state[0]), float(state[1])
        psi = float(state[2]) if state.shape[0] > 2 else 0.0
        # Straight horizontal path along +x: s=x clipped to [0, L], e_⊥ = y,
        # e_ψ = ψ (path tangent = 0).
        s = max(0.0, min(length, x))
        e_perp = y
        e_psi = psi
        return s, e_perp, e_psi

    return _project


if __name__ == "__main__":
    # Smoke: zero-error trajectory → only surge-deviation term remains.
    H = 10
    traj = np.zeros((H + 1, 5))
    traj[:, 0] = np.linspace(0, 15, H + 1)  # x advances
    traj[:, 3] = 1.5  # surge = u_target
    cost = FrenetQuadraticCost(w_e=10.0, w_psi=1.0, w_u=0.1, u_target=1.5)
    proj = straight_path_projector(length=30.0)
    c0 = cost(traj, proj)
    # Now add 0.5 m lateral offset → cost should jump by H * w_e * 0.25.
    traj_off = traj.copy()
    traj_off[:, 1] = 0.5
    c1 = cost(traj_off, proj)
    print(f"cost.py smoke: zero-error cost={c0:.6f}, with-offset cost={c1:.6f}, Δ={c1-c0:.4f} (expected≈{H*10.0*0.25})")
    assert np.isfinite(c0) and np.isfinite(c1)
    assert c1 > c0

    # w_r self-test: back-compat (w_r=0 → bit-identical) and
    # w_r>0 with u_seq → analytic check H · w_r · r².
    cost_wr0 = FrenetQuadraticCost(w_e=10.0, w_psi=1.0, w_u=0.1, w_r=0.0,
                                   u_target=1.5)
    c0_wr0 = cost_wr0(traj, proj)
    assert c0_wr0 == c0, f"w_r=0 not bit-identical: {c0_wr0} vs {c0}"
    print(f"cost.py smoke (w_r=0 back-compat): {c0_wr0} == {c0} ✓")

    cost_wr = FrenetQuadraticCost(w_e=10.0, w_psi=1.0, w_u=0.1, w_r=1.0,
                                  u_target=1.5)
    u_seq_zero = np.zeros((H, 2))
    u_seq_test = np.zeros((H, 2))
    u_seq_test[:, 1] = 0.3  # r_cmd = 0.3 rad/s for each step
    c0_wr_zero = cost_wr(traj, proj, u_seq=u_seq_zero)
    c0_wr_r = cost_wr(traj, proj, u_seq=u_seq_test)
    expected_delta = H * 1.0 * 0.09  # = 0.9
    actual_delta = c0_wr_r - c0_wr_zero
    print(f"cost.py smoke (w_r=1, r=0.3): Δcost={actual_delta:.6f} "
          f"(expected H·w_r·r²={expected_delta:.6f})")
    assert abs(actual_delta - expected_delta) < 1e-12

    # Negative test: w_r > 0 without u_seq → ValueError.
    try:
        cost_wr(traj, proj)
        raise AssertionError("expected ValueError for w_r>0 with u_seq=None")
    except ValueError as e:
        print(f"cost.py smoke (w_r>0, u_seq=None): caught ValueError ✓ ({e})")
