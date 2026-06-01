"""Horizontal Nomoto + vertical pitch first-order AUV plant (decoupled).

Theory references (accompanying paper):
- Reduced-order AUV dynamics, Sec. 2.1 — kinematics x-y-psi convention
- C1 geometric feasibility, Sec. 3.1 — pitch <= 30 deg hard cap (vertical)
- Nomoto first-order tau_r * r_dot = K_r * delta - r (Sec. 2.1)
- gamma_max derivation feeds AUVConfig

Scope:
- AUVConfig dataclass (Phi_AUV scalar fields)
- step_horizontal(state, u_cmd, r_cmd, cfg, dt) -> next_state
    state = [x, y, psi, u, r], dynamics:
      x_dot = u * cos(psi)
      y_dot = u * sin(psi)
      psi_dot = r
      tau_u * u_dot = (u_cmd - u)
      tau_r * r_dot = K_r * delta_rudder - r   where r_cmd is the rudder-equivalent
                                                command interpreted as desired yaw rate
- step_vertical(vertical_state, theta_cmd, cfg, dt) -> next_vertical_state
    vertical_state = [z, theta], dynamics:
      z_dot   = -u * sin(theta)   (positive theta = nose-up, z is depth-down)
      tau_th * theta_dot = theta_ss(rpm) - theta
      hard cap: |theta| <= pi/6
- RK4 integration (hand-written 4-stage)
- Saturations: |r| <= r_max, |r_dot| <= dot_r_max, u in [0, u_max]

Conventions:
- numpy + scipy only
- All constants come from AUVConfig (no hardcoded magic numbers in dynamics)
- No global numpy random; this module is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Tuple

import numpy as np

# Pitch cap (C1 geometric feasibility, accompanying paper Sec. 3.1): |theta| <= 30 deg.
PITCH_CAP_RAD: float = np.pi / 6.0  # 30 deg


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------


def _default_R_min_table(u: float) -> float:
    """Conservative R_min(u) placeholder (anchor R_min(u_900)=7.20 m).

    This module only needs the *interface*; phi_auv.py supplies the real
    interpolation against T2. Default returns 7.20 m so step_horizontal works
    in isolation for the __main__ smoke. The full Φ_AUV table is injected by
    callers (wiring phi_auv -> AUVConfig.R_min_table).
    """
    return 7.20


def _default_T_r_table(u: float) -> float:
    """Conservative tau_r(u) placeholder (Nomoto T_r + T6 anchor).

    Replaced by phi_auv.T_r(u) in production. Default ~1.2 s @ u~1.5 m/s
    is order-of-magnitude consistent with T6.
    """
    return 1.2


def _default_s95_table(u: float) -> float:
    """Conservative s_95(u) placeholder (from T6). Default 6 m."""
    return 6.0


def _default_theta_ss_table(rpm: float) -> float:
    """Conservative theta_ss(rpm) placeholder (T3 anchor).

    Default linear ramp; real T3 4-point table is injected by phi_auv.
    Capped to PITCH_CAP_RAD inside step_vertical regardless of table.
    """
    return float(np.clip(rpm / 700.0 * np.deg2rad(22.6), -PITCH_CAP_RAD, PITCH_CAP_RAD))


@dataclass
class AUVConfig:
    """Phi_AUV scalar fields + saturation limits for the decoupled AUV plant.

    Theory references (accompanying paper):
    - Phi_AUV 8-component definition (v_max, R_min, T_r, s95, o_kappa,
      theta_ss, gamma_max, (a,b)); reduced-order AUV dynamics, Sec. 2.1.
    - Nomoto first-order parameters (tau_r := T_r), Sec. 2.1.

    All table fields are Callables (float -> float) so phi_auv.py can plug
    in either dict-backed interpolators or analytic forms uniformly.

    The surge time-constant tau_u is a modeling choice (default 0.5 s,
    conservative w.r.t. real AUV inertia). Likewise tau_th = 1.0 s for
    vertical pitch first-order.

    K_r is the Nomoto rudder gain (rad/s per rad-of-rudder). The "rudder
    command" r_cmd is interpreted directly as a desired yaw-rate setpoint,
    so we keep K_r = 1.0 (unit pass-through); the MPPI layer can override.
    """

    # --- Phi_AUV 8 scalar components (reduced-order dynamics, Sec. 2.1) -----
    v_max: float = 2.512                              # T1
    u_max: float = 2.5                                # surge upper sat (config yaml)
    R_min_table: Callable[[float], float] = field(
        default_factory=lambda: _default_R_min_table
    )                                                 # T2
    T_r_table: Callable[[float], float] = field(
        default_factory=lambda: _default_T_r_table
    )                                                 # T6
    s95_table: Callable[[float], float] = field(
        default_factory=lambda: _default_s95_table
    )                                                 # T6
    o_kappa: float = 0.524                            # T6 peak +52.4% @ RPM700
    theta_ss_table: Callable[[float], float] = field(
        default_factory=lambda: _default_theta_ss_table
    )                                                 # T3
    gamma_max: float = np.deg2rad(22.6)               # @ RPM700

    # --- Saturation limits --------------------------------------------------
    r_max: float = np.deg2rad(18.9)                   # T6 max |r| @ RPM1500 ~18.9 deg/s
    dot_r_max: float = np.deg2rad(60.0)               # conservative rate cap (deg/s^2)
    rpm_max: float = 1500.0                           # T1 anchor
    delta_rudder_max: float = np.deg2rad(30.0)        # mechanical rudder cap

    # --- Time constants (modeling) ------------------------------------------
    tau_u: float = 0.5                                # surge first-order (default)
    tau_th: float = 1.0                               # pitch first-order
    K_r: float = 1.0                                  # Nomoto rudder gain

    # --- Convenience accessors ---------------------------------------------
    def R_min(self, u: float) -> float:
        """R_min(u) (m)."""
        return float(self.R_min_table(u))

    def T_r(self, u: float) -> float:
        """tau_r = T_r(u) (s)."""
        return float(self.T_r_table(u))

    def s95(self, u: float) -> float:
        """s_95(u) (m)."""
        return float(self.s95_table(u))

    def theta_ss(self, rpm: float) -> float:
        """theta_ss(rpm) (rad) — T3 anchor, hard-capped externally."""
        return float(self.theta_ss_table(rpm))


# ---------------------------------------------------------------------------
# Hand-written 4-stage RK4 (deterministic, no scipy.integrate overhead)
# ---------------------------------------------------------------------------


def _rk4_step(
    f: Callable[[np.ndarray], np.ndarray],
    y: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Classical RK4 for time-invariant f(y).

    Used by both horizontal and vertical step functions. Time-invariance is
    fine here (commands held constant over dt).
    """
    k1 = f(y)
    k2 = f(y + 0.5 * dt * k1)
    k3 = f(y + 0.5 * dt * k2)
    k4 = f(y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# ---------------------------------------------------------------------------
# Horizontal dynamics (Nomoto first-order)
# ---------------------------------------------------------------------------


def step_horizontal(
    state: np.ndarray,
    u_cmd: float,
    r_cmd: float,
    cfg: AUVConfig,
    dt: float,
    phi_auv_for_r_cap: Optional[Any] = None,
) -> np.ndarray:
    """Advance horizontal state one dt via RK4 (Nomoto first-order + kinematics).

    Theory (accompanying paper, Sec. 2.1): Nomoto first-order
        tau_r * r_dot = K_r * delta_rudder - r
    where we interpret r_cmd as the desired yaw rate; the effective
    "rudder angle" is then delta = clip(r_cmd / K_r, ±delta_rudder_max).
    Kinematics:
        x_dot   = u * cos(psi)
        y_dot   = u * sin(psi)
        psi_dot = r
    Surge first-order: tau_u * u_dot = (u_cmd - u).

    Saturations applied at the *commanded* level (rudder clipping) and at the
    *state* level (post-integration |r| <= r_max, u in [0, u_max], |r_dot|
    via the underlying Nomoto coefficient — we additionally
    project |r| after the step; the explicit dot_r_max is honored by clipping
    the achievable r-step in one dt).

    Speed-aware curvature cap
    -------------------------
    The horizontal turning rate is kinematically tied to surge via
    `κ = r / u`, so the *achievable* yaw rate at speed u is bounded by
    `r ≤ κ_max(u) · u = u / R_min(u)`. When `phi_auv_for_r_cap` is
    supplied (a `PhiAUV`-shaped object exposing `kappa_max(u: float)
    → float`), the *commanded* r_cmd is hard-saturated BEFORE the
    Nomoto integration:

        r_cap = phi_auv_for_r_cap.kappa_max(u) * u
        r_cmd ← clip(r_cmd, -r_cap, +r_cap)

    This enforces the C1 controller-free necessity wall at the plant
    level: even if a controller commands a κ > κ_max(u), the plant
    saturates the rudder demand to the kinematic ceiling.

    Theory (accompanying paper): C1 geometric feasibility, Sec. 3.1
    (horizontal necessity wall; R_min anchor; κ_max = 1/R_min).

    Back-compat: when `phi_auv_for_r_cap is None` (default), behaviour
    is bit-identical to the uncapped implementation (only the existing
    `r_max` / `dot_r_max` post-integration clips apply).

    Parameters
    ----------
    state : np.ndarray, shape (5,)
        [x, y, psi, u, r] in [m, m, rad, m/s, rad/s].
    u_cmd : float
        Surge command (m/s); clipped to [0, cfg.u_max].
    r_cmd : float
        Yaw-rate command (rad/s); interpreted as rudder-equivalent setpoint.
    cfg : AUVConfig
        Plant config.
    dt : float
        Integration step (s).
    phi_auv_for_r_cap : Optional[PhiAUV], default None
        If supplied, additionally hard-saturate r_cmd to
        `±phi_auv_for_r_cap.kappa_max(state[3]) · state[3]` (the speed-
        aware curvature ceiling). Default `None` → uncapped back-compat.

    Returns
    -------
    next_state : np.ndarray, shape (5,)
        Saturated next state.
    """
    if state.shape != (5,):
        raise ValueError(f"horizontal state must have shape (5,), got {state.shape}")

    # --- Command-level saturations -----------------------------------------
    u_cmd_sat = float(np.clip(u_cmd, 0.0, cfg.u_max))
    # Speed-aware r-cap (C1 geometric feasibility, accompanying paper Sec. 3.1).
    # The κ = r/u kinematic identity bounds r by κ_max(u)·u at the
    # *current* surge speed `state[3]`. This is the C1 wall enforced
    # at the plant level: controller cannot deliver κ > κ_max(u).
    if phi_auv_for_r_cap is not None:
        u_for_cap = float(state[3])
        # Guard u → 0: at standstill, R_min is undefined; skip the cap.
        if u_for_cap > 1e-6:
            r_cap_speed = float(phi_auv_for_r_cap.kappa_max(u_for_cap)) * u_for_cap
            r_cmd = float(np.clip(r_cmd, -r_cap_speed, r_cap_speed))
    # rudder angle from r_cmd via Nomoto gain K_r; clip to mechanical cap
    delta = float(np.clip(r_cmd / max(cfg.K_r, 1e-12),
                          -cfg.delta_rudder_max, cfg.delta_rudder_max))

    def f(y: np.ndarray) -> np.ndarray:
        x_, y_, psi_, u_, r_ = y
        x_dot = u_ * np.cos(psi_)
        y_dot = u_ * np.sin(psi_)
        psi_dot = r_
        u_dot = (u_cmd_sat - u_) / cfg.tau_u
        r_dot = (cfg.K_r * delta - r_) / cfg.T_r(u_)
        return np.array([x_dot, y_dot, psi_dot, u_dot, r_dot], dtype=float)

    nxt = _rk4_step(f, state.astype(float), dt)

    # --- State-level saturations -------------------------------------------
    # surge in [0, u_max]
    nxt[3] = float(np.clip(nxt[3], 0.0, cfg.u_max))
    # |r| <= r_max
    nxt[4] = float(np.clip(nxt[4], -cfg.r_max, cfg.r_max))
    # dot_r limit: project change in r over dt
    dr = nxt[4] - state[4]
    dr_max = cfg.dot_r_max * dt
    if abs(dr) > dr_max:
        nxt[4] = state[4] + np.sign(dr) * dr_max

    return nxt


# ---------------------------------------------------------------------------
# Horizontal dynamics — K-batched (vectorized) variant for MPPI rollouts
# ---------------------------------------------------------------------------


def _rk4_step_vec(
    f: Callable[[np.ndarray], np.ndarray],
    y_K: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Classical RK4 for a (K, n) batched, time-invariant f(y_K) → (K, n).

    Identical 4-stage Butcher tableau to ``_rk4_step``; only the leading
    K-axis differs. The plant is K-independent per rollout (no inter-K
    coupling), so each stage is a single broadcast call on (K, n).
    """
    k1 = f(y_K)
    k2 = f(y_K + 0.5 * dt * k1)
    k3 = f(y_K + 0.5 * dt * k2)
    k4 = f(y_K + dt * k3)
    return y_K + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def step_horizontal_vec(
    state_K: np.ndarray,
    u_cmd_K: np.ndarray,
    r_cmd_K: np.ndarray,
    cfg: AUVConfig,
    dt: float,
    phi_auv_for_r_cap: Optional[Any] = None,
) -> np.ndarray:
    """K-batched ``step_horizontal`` — identical semantics, leading K axis.

    Used by the ``mppi/rollout.py`` vectorized path. All K
    particles are independent (no inter-K coupling), so this is just a
    numpy broadcast of the scalar Nomoto + kinematics RK4.

    Parameters
    ----------
    state_K : np.ndarray, shape (K, 5)
        K copies of horizontal state ``[x, y, psi, u, r]`` in
        ``[m, m, rad, m/s, rad/s]``.
    u_cmd_K : np.ndarray, shape (K,)
        Per-K surge commands (m/s); clipped to ``[0, cfg.u_max]``.
    r_cmd_K : np.ndarray, shape (K,)
        Per-K yaw-rate commands (rad/s); interpreted as rudder-equivalent
        setpoints via Nomoto gain ``cfg.K_r``.
    cfg : AUVConfig
        Plant config.
    dt : float
        Integration step (s).
    phi_auv_for_r_cap : Optional[PhiAUV], default None
        If supplied, per-K r_cmd is hard-saturated to
        ``±phi_auv_for_r_cap.kappa_max(u_K) · u_K`` (the speed-aware
        curvature ceiling). The PhiAUV.kappa_max method now accepts
        ndarray input (see ``phi_auv.py``), so this is a single
        broadcast call. Identical to the scalar path semantics.

    Returns
    -------
    state_next_K : np.ndarray, shape (K, 5)
        Per-K saturated next state.

    Theory references (accompanying paper)
    --------------------------------------
    Reduced-order AUV dynamics, Sec. 2.1 (kinematics x-y-psi convention;
    Nomoto first-order); MPPI K-rollouts, Sec. 2.2 (estimator-form
    invariant under scalar↔vectorized dispatch); C1 geometric
    feasibility, Sec. 3.1 (R_min anchor, drives the speed-aware r-cap).
    """
    state_K = np.asarray(state_K, dtype=np.float64)
    if state_K.ndim != 2 or state_K.shape[1] != 5:
        raise ValueError(
            f"state_K must have shape (K, 5); got {state_K.shape}"
        )
    K = state_K.shape[0]
    u_cmd_K = np.asarray(u_cmd_K, dtype=np.float64).reshape(K)
    r_cmd_K = np.asarray(r_cmd_K, dtype=np.float64).reshape(K)

    # --- Command-level saturations -----------------------------------------
    u_cmd_sat_K = np.clip(u_cmd_K, 0.0, cfg.u_max)

    # Speed-aware r-cap (C1 geometric feasibility, accompanying paper Sec. 3.1).
    # Per-K: r_cap_k = kappa_max(u_k) * u_k. Vectorized PhiAUV.kappa_max
    # (see phi_auv.py) accepts an ndarray and returns same-shape ndarray.
    # The u → 0 guard (R_min undefined at standstill) mirrors the scalar
    # path: rows with u < 1e-6 retain the original r_cmd (no cap).
    if phi_auv_for_r_cap is not None:
        u_for_cap_K = state_K[:, 3]
        valid = u_for_cap_K > 1e-6
        # Default cap = +inf for invalid rows (np.clip returns original).
        r_cap_K = np.full(K, np.inf, dtype=np.float64)
        if np.any(valid):
            u_valid = u_for_cap_K[valid]
            kappa_valid = np.asarray(
                phi_auv_for_r_cap.kappa_max(u_valid), dtype=np.float64
            ).reshape(-1)
            r_cap_K[valid] = kappa_valid * u_valid
        r_cmd_K = np.clip(r_cmd_K, -r_cap_K, r_cap_K)

    # Rudder angle via Nomoto gain K_r; clip to mechanical cap.
    K_r_safe = max(cfg.K_r, 1e-12)
    delta_K = np.clip(
        r_cmd_K / K_r_safe, -cfg.delta_rudder_max, cfg.delta_rudder_max
    )

    # --- RK4 vectorized over (K, 5) ----------------------------------------
    # cfg.T_r is a scalar callable (float → float). We do not vectorize
    # the T_r lookup inside f: the *Nomoto time constant* enters as a
    # per-K coefficient, but the closure form `cfg.T_r(u_)` cannot be
    # broadcast generically because user-supplied T_r tables in
    # AUVConfig might be plain Python lambdas. We dispatch on a vector
    # path when phi_auv_for_r_cap is supplied (its T_r already accepts
    # ndarray), and fall back to np.vectorize otherwise.
    if phi_auv_for_r_cap is not None and hasattr(phi_auv_for_r_cap, "T_r"):
        def _T_r_vec(u_K: np.ndarray) -> np.ndarray:
            return np.asarray(
                phi_auv_for_r_cap.T_r(u_K), dtype=np.float64
            ).reshape(-1)
    else:
        # Generic fallback: lift scalar cfg.T_r to a vector callable.
        _T_r_scalar = cfg.T_r
        _T_r_vfunc = np.vectorize(_T_r_scalar, otypes=[np.float64])

        def _T_r_vec(u_K: np.ndarray) -> np.ndarray:
            return _T_r_vfunc(u_K)

    def f(y_K: np.ndarray) -> np.ndarray:
        # y_K columns: [x, y, psi, u, r]
        psi_ = y_K[:, 2]
        u_ = y_K[:, 3]
        r_ = y_K[:, 4]
        x_dot = u_ * np.cos(psi_)
        y_dot = u_ * np.sin(psi_)
        psi_dot = r_
        u_dot = (u_cmd_sat_K - u_) / cfg.tau_u
        T_r_K = _T_r_vec(u_)
        # Guard divide-by-zero in T_r (should never happen with T6 table).
        T_r_K = np.where(T_r_K > 1e-12, T_r_K, 1e-12)
        r_dot = (cfg.K_r * delta_K - r_) / T_r_K
        return np.column_stack([x_dot, y_dot, psi_dot, u_dot, r_dot])

    nxt = _rk4_step_vec(f, state_K, dt)

    # --- State-level saturations (broadcast) -------------------------------
    nxt[:, 3] = np.clip(nxt[:, 3], 0.0, cfg.u_max)
    nxt[:, 4] = np.clip(nxt[:, 4], -cfg.r_max, cfg.r_max)
    # dot_r rate cap: |Δr| ≤ dot_r_max · dt.
    dr_K = nxt[:, 4] - state_K[:, 4]
    dr_max = cfg.dot_r_max * dt
    over = np.abs(dr_K) > dr_max
    if np.any(over):
        nxt[over, 4] = state_K[over, 4] + np.sign(dr_K[over]) * dr_max

    return nxt


# ---------------------------------------------------------------------------
# Vertical dynamics (first-order pitch + depth)
# ---------------------------------------------------------------------------


def step_vertical(
    vertical_state: np.ndarray,
    theta_cmd: float,
    cfg: AUVConfig,
    dt: float,
    u: float = 1.5,
) -> np.ndarray:
    """Advance vertical state one dt via RK4 with hard pitch cap.

    Theory (accompanying paper, C1 geometric feasibility, Sec. 3.1):
        tau_th * theta_dot = theta_cmd_eff - theta
        |theta| <= pi/6  (hard cap, 30 deg)
        z_dot = -u * sin(theta)    (z = depth, positive = down)

    The cap is applied to *both* the command and the post-integration state,
    so even an aggressive theta_cmd = 40 deg input produces |theta| <= 30 deg
    asymptotically.

    Parameters
    ----------
    vertical_state : np.ndarray, shape (2,)
        [z, theta] in [m, rad].
    theta_cmd : float
        Commanded pitch angle (rad). Capped to ±PITCH_CAP_RAD internally.
    cfg : AUVConfig
        Plant config (uses cfg.tau_th).
    dt : float
        Integration step (s).
    u : float, default 1.5
        Surge speed (m/s) for depth kinematics. Decoupled from horizontal
        state so the caller can pass the current u from step_horizontal.

    Returns
    -------
    next_vertical_state : np.ndarray, shape (2,)
        [z, theta] with |theta| <= PITCH_CAP_RAD.
    """
    if vertical_state.shape != (2,):
        raise ValueError(
            f"vertical state must have shape (2,), got {vertical_state.shape}"
        )

    # Hard cap on the *command* before injection (pitch cap).
    theta_cmd_eff = float(np.clip(theta_cmd, -PITCH_CAP_RAD, PITCH_CAP_RAD))

    def f(y: np.ndarray) -> np.ndarray:
        z_, theta_ = y
        z_dot = -u * np.sin(theta_)
        theta_dot = (theta_cmd_eff - theta_) / cfg.tau_th
        return np.array([z_dot, theta_dot], dtype=float)

    nxt = _rk4_step(f, vertical_state.astype(float), dt)

    # Hard cap on the *state* after integration (belt-and-suspenders).
    nxt[1] = float(np.clip(nxt[1], -PITCH_CAP_RAD, PITCH_CAP_RAD))

    return nxt


# ---------------------------------------------------------------------------
# __main__ smoke
# ---------------------------------------------------------------------------


def _smoke() -> Tuple[np.ndarray, np.ndarray]:
    """1 s straight + 1 s turn + 1 s pitch — print no-NaN + final state.

    Acceptance: all states finite, |theta| <= pi/6.
    """
    cfg = AUVConfig()
    dt = 0.01
    n = int(1.0 / dt)

    # --- 1 s straight at u_cmd=1.5, r_cmd=0 ---
    s_h = np.array([0.0, 0.0, 0.0, 1.5, 0.0])
    for _ in range(n):
        s_h = step_horizontal(s_h, u_cmd=1.5, r_cmd=0.0, cfg=cfg, dt=dt)
    # --- 1 s turn at u_cmd=1.5, r_cmd=10 deg/s ---
    for _ in range(n):
        s_h = step_horizontal(s_h, u_cmd=1.5, r_cmd=np.deg2rad(10.0),
                              cfg=cfg, dt=dt)
    # --- 1 s pitch command 40 deg (should cap at 30 deg) ---
    s_v = np.array([0.0, 0.0])
    for _ in range(n):
        s_v = step_vertical(s_v, theta_cmd=np.deg2rad(40.0),
                            cfg=cfg, dt=dt, u=s_h[3])

    assert np.all(np.isfinite(s_h)), f"horizontal NaN: {s_h}"
    assert np.all(np.isfinite(s_v)), f"vertical NaN: {s_v}"
    assert abs(s_v[1]) <= PITCH_CAP_RAD + 1e-9, f"pitch cap violated: {s_v[1]}"
    return s_h, s_v


def _smoke_vec_parity() -> Tuple[float, Tuple[int, int]]:
    """Vectorized vs scalar parity check (K=10).

    Compares ``step_horizontal_vec(state_K, u_K, r_K, …)`` against a
    Python loop of per-K ``step_horizontal(state_K[k], …)``. The two
    paths must be bit-identical (RK4 is a closed-form polynomial in
    the inputs; broadcasting is exact in float64).

    Returns
    -------
    max_abs_diff : float
        Max absolute difference vec vs scalar over all (K, 5) entries.
    shape : tuple
        ``state_next_K_vec.shape`` (sanity).
    """
    from sim_python.models.phi_auv import PhiAUV

    phi = PhiAUV()
    cfg = AUVConfig(
        u_max=2.5,
        R_min_table=phi.R_min,
        T_r_table=phi.T_r,
        s95_table=phi.s95,
        theta_ss_table=phi.theta_ss,
    )
    K = 10
    # Varied initial conditions across K to exercise broadcasting.
    rng = np.random.default_rng(0)
    state_K = np.column_stack([
        rng.uniform(0.0, 10.0, K),                # x
        rng.uniform(-0.5, 0.5, K),                # y
        rng.uniform(-0.3, 0.3, K),                # psi
        rng.uniform(0.8, 2.0, K),                 # u (>0, away from cap-guard)
        rng.uniform(-0.1, 0.1, K),                # r
    ])
    u_cmd_K = np.full(K, 1.5)
    r_cmd_K = np.linspace(-0.3, 0.3, K)
    dt = 0.05  # representative MPPI rollout_dt

    state_next_K_vec = step_horizontal_vec(
        state_K, u_cmd_K, r_cmd_K, cfg, dt, phi_auv_for_r_cap=phi,
    )
    state_next_K_scalar = np.array([
        step_horizontal(state_K[k], u_cmd_K[k], r_cmd_K[k], cfg, dt,
                        phi_auv_for_r_cap=phi)
        for k in range(K)
    ])
    diff = float(np.max(np.abs(state_next_K_vec - state_next_K_scalar)))
    return diff, state_next_K_vec.shape


if __name__ == "__main__":
    sh, sv = _smoke()
    print("SMOKE PASS — no NaN, pitch cap honored.")
    print(f"horizontal final [x, y, psi, u, r] = "
          f"[{sh[0]:+.4f}, {sh[1]:+.4f}, {sh[2]:+.4f}, "
          f"{sh[3]:+.4f}, {sh[4]:+.4f}]")
    print(f"vertical   final [z, theta(rad), theta(deg)] = "
          f"[{sv[0]:+.4f}, {sv[1]:+.4f}, {np.rad2deg(sv[1]):+.4f}]")
    print(f"PITCH_CAP_RAD = {PITCH_CAP_RAD:.6f} "
          f"(= {np.rad2deg(PITCH_CAP_RAD):.1f} deg)")

    # Vectorized K-batch parity check.
    diff, shape = _smoke_vec_parity()
    print(f"\n[vec parity] K=10 step_horizontal_vec vs scalar:")
    print(f"  shape          = {shape} (expected (10, 5))")
    print(f"  max abs diff   = {diff:.3e} (target < 1e-10)")
    assert shape == (10, 5), f"shape mismatch: {shape}"
    assert diff < 1e-10, f"parity diff {diff:.3e} >= 1e-10"
    print(f"[vec parity] PASS — vectorized matches scalar to {diff:.1e}")
