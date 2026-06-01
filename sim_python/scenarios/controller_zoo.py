"""Controller zoo for the C1 horizontal sweep (controller-free necessity).

Implements 4 controllers, all returning a *callable*
``controller(state, path, rng, **state_dict) → (u_cmd, r_cmd)`` with the
same signature, so the C1 probe scenario can dispatch uniformly:

  • ``P`` (proportional + rate damping):
        r_cmd = k_p · (−e_ψ) + k_d · (κ_target · u − r)
    Pure state feedback; no preview, no LOS.
  • ``LOS`` (Fossen line-of-sight, §10.1.1, with feedback-linearisation
    fallback for tight-arc stability):
        ψ_LOS = atan2(y_la − y, x_la − x)   (look-ahead target on path)
        r_cmd = κ_path · u + k_p · (ψ_LOS − ψ)
  • ``openloop`` (naive feedforward, no error feedback):
        r_cmd = κ_target · u_target
    The controller-zoo "null hypothesis": commands what the path-required
    curvature would need at the nominal surge speed.
  • ``mppi`` (locked anchor, free-energy MPPI; accompanying paper,
    Sec. 2.2): wraps ``MPPIController`` with the anchor block from
    ``nominal_anchor.yaml`` (Sigma_diag = Sigma_diag_base · Sigma_scale,
    λ=0.3 [λ-lock guard], K, H, cost_w). Persists across timesteps within
    a single episode (warm-start), but is constructed *per simulation*
    from the string name + ``anchor_dict`` so parallel workers never need
    to pickle live controller closures.

The C1 controller-free necessity result (accompanying paper, Sec. 3.1)
requires that *all four* controllers fail at the same κ-wall: the wall
lives in the plant (speed-aware r-cap inside ``step_horizontal``) and no
controller — however clever — can deliver κ_achieved > κ_max(u). This
module is therefore the *contrapositive* of "no controller fixes C1":
we instantiate four genuinely different controllers and let the C1
probe sweep show all four hit the wall.

State conventions
-----------------
- ``state``: ``np.ndarray`` shape ``(5,)`` = ``[x, y, ψ, u, r]`` (the
  horizontal sub-state of ``sim_python.models.auv_3d_decoupled``).
- ``path``: a callable ``s → (x_p, y_p, ψ_tangent, κ_signed)`` matching
  ``sim_python.models.frenet.PathCallable``. The C1 probe scenario
  builds this from the straight-intro + circular-arc geometry.
- ``rng``: explicit ``np.random.Generator``; MPPI consumes it for noise
  draws, the other three ignore it.
- ``**state_dict``: scenario-passed kwargs. Must include ``frenet`` (a
  ``FrenetFrame``) for projection-based controllers (P, LOS); MPPI
  takes its own projector built at construction time.

Theory cites
------------
- Controller-free necessity (accompanying paper, Sec. 3.1): this module
  is the empirical instrument that exercises it across 4 controllers.
- MPPI free-energy estimator + Frenet quadratic cost (accompanying
  paper, Sec. 2.2; consumed by ``make_mppi_controller``).
- λ MUST stay at 0.3 (locked anchor, ``nominal_anchor.yaml``);
  ``make_mppi_controller`` asserts.
- Fossen §10.1.1: line-of-sight guidance (LOS controller).
- 1/R_min(u) wall; controllers cannot beat it (accompanying paper,
  Sec. 3.1).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

# Late imports inside ``make_mppi_controller`` keep import-time light and
# avoid pulling MPPI/auv plumbing into P/LOS/openloop rows where it isn't
# used (keeps the P/LOS/openloop paths parallel-safe).


# ---------------------------------------------------------------------------
# Type aliases.
# ---------------------------------------------------------------------------
PathCallable = Callable[[float], Tuple[float, float, float, float]]
ControllerCallable = Callable[..., Tuple[float, float]]


# ---------------------------------------------------------------------------
# Default gains (kept verbose-with-comments; not yaml-tunable because the
# C1 necessity proof must demonstrate the wall lives at the *plant*, NOT
# at the controller gains).
# ---------------------------------------------------------------------------

# P controller: heading-error + rate-damping gains (k_p=1.5 rad/s per rad
# of heading error; k_d=1.0 damping). Order-of-magnitude consistent with
# Nomoto T_r ≈ 0.2 s.
_P_KP_DEFAULT: float = 1.5
_P_KD_DEFAULT: float = 1.0

# LOS controller defaults (Fossen §10.1.1).
_LOS_LOOKAHEAD_DEFAULT: float = 1.5  # m
_LOS_KP_HEADING_DEFAULT: float = 1.0  # rad/s per rad of LOS-heading error


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


def _wrap_angle(a: float) -> float:
    """Wrap angle to (−π, π] (standard SO(2) chart)."""
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def _project_via_frenet(
    frenet: Any, state: np.ndarray
) -> Tuple[float, float, float]:
    """Run Frenet projection on the planar pose (x, y, ψ) sub-state.

    Wraps ``FrenetFrame.project`` so the controllers can be agnostic to
    the projector implementation; in particular, P/LOS receive the same
    ``frenet`` instance as the scenario diagnostic frame so caches stay
    warm.
    """
    pose = (float(state[0]), float(state[1]), float(state[2]))
    s, e_perp, e_psi = frenet.project(pose)
    return float(s), float(e_perp), float(e_psi)


def _path_query(path: PathCallable, s: float) -> Tuple[float, float, float, float]:
    """Call ``path(s)`` defensively; return 4-tuple of floats."""
    x_p, y_p, psi_t, kappa = path(float(s))
    return float(x_p), float(y_p), float(psi_t), float(kappa)


# ---------------------------------------------------------------------------
# Controller 1 — P (proportional + rate damping).
# ---------------------------------------------------------------------------


def _controller_P_impl(
    state: np.ndarray,
    path: PathCallable,
    rng: Optional[np.random.Generator],
    *,
    u_target: float,
    k_p: float = _P_KP_DEFAULT,
    k_d: float = _P_KD_DEFAULT,
    frenet: Optional[Any] = None,
    **_unused: Any,
) -> Tuple[float, float]:
    """P controller: cruise at ``u_target``, drive heading + rate to track κ_local.

    Implements

        r_cmd = k_p · (−e_ψ) + k_d · (κ_local · u − r)

    where κ_local is read from ``path`` at the current Frenet arc-length
    ``s`` (so the feedforward term respects the path's local curvature).
    Pure state feedback — no preview, no LOS. The C1 wall is exercised
    by the plant-level ``step_horizontal(..., phi_auv_for_r_cap=phi_auv)``
    saturation; this controller can request any r_cmd and still hit the
    wall when κ_path > 1/R_min(u).

    Parameters
    ----------
    state : np.ndarray, shape (5,)
        Horizontal state ``[x, y, ψ, u, r]``.
    path : PathCallable
        ``s → (x, y, ψ_tangent, κ_signed)``.
    rng : np.random.Generator or None
        Ignored (kept for uniform controller signature; required by the
        dispatcher).
    u_target : float
        Cruise surge command (m/s); typically a per-row axis value.
    k_p, k_d : float
        Heading-error + rate-damping gains.
    frenet : FrenetFrame or None
        Frenet projector instance. Required (the P controller needs
        e_ψ); if absent the controller falls back to *no projection*
        and uses the world-frame heading ψ directly with κ_local from
        ``path`` clamped to s=0 (degraded but still finite).

    Returns
    -------
    (u_cmd, r_cmd) : tuple of float
    """
    del rng  # unused
    u_state = float(state[3])
    r_state = float(state[4])

    if frenet is not None:
        s, _e_perp, e_psi = _project_via_frenet(frenet, state)
        _, _, _, kappa_local = _path_query(path, s)
    else:
        # Degraded fallback (kept finite per smoke-test contract).
        _, _, psi_t, kappa_local = _path_query(path, 0.0)
        e_psi = _wrap_angle(float(state[2]) - psi_t)

    # r_cmd = k_p · (−e_ψ) + k_d · (κ_local · u − r): drive e_ψ → 0 with
    # rate damping anchored at the path's required steady-state turn rate.
    r_cmd = k_p * (-e_psi) + k_d * (kappa_local * u_state - r_state)
    return float(u_target), float(r_cmd)


def controller_P(
    *, u_target: float, k_p: float = _P_KP_DEFAULT, k_d: float = _P_KD_DEFAULT
) -> ControllerCallable:
    """Return a P-controller callable bound to ``u_target`` + gains.

    The returned callable matches the uniform signature
    ``(state, path, rng, **state_dict) → (u_cmd, r_cmd)``.

    Theory cite: controller-free necessity (accompanying paper, Sec. 3.1).
    """

    def _fn(
        state: np.ndarray,
        path: PathCallable,
        rng: Optional[np.random.Generator] = None,
        **state_dict: Any,
    ) -> Tuple[float, float]:
        return _controller_P_impl(
            state, path, rng,
            u_target=u_target, k_p=k_p, k_d=k_d,
            **state_dict,
        )

    _fn.__name__ = "controller_P"
    return _fn


# ---------------------------------------------------------------------------
# Controller 2 — LOS (line-of-sight + feedback-linearisation fallback).
# ---------------------------------------------------------------------------


def _controller_LOS_impl(
    state: np.ndarray,
    path: PathCallable,
    rng: Optional[np.random.Generator],
    *,
    u_target: float,
    lookahead: float = _LOS_LOOKAHEAD_DEFAULT,
    k_p_heading: float = _LOS_KP_HEADING_DEFAULT,
    frenet: Optional[Any] = None,
    path_length: Optional[float] = None,
    **_unused: Any,
) -> Tuple[float, float]:
    """Fossen-style LOS guidance with feedback-linearisation r_cmd term.

    Implements:

      1. Project current pose to (s, e_⊥, e_ψ) via Frenet.
      2. Look-ahead arc-length: s_la = min(s + lookahead, L − 0.1).
      3. LOS heading: ψ_LOS = atan2(y_la − y, x_la − x).
      4. e_ψ_LOS = wrap(ψ_LOS − ψ).
      5. r_cmd = κ_local · u + k_p · e_ψ_LOS
         (feedback-linearisation feedforward + heading correction;
         fallback for tight-arc instability).

    On a straight path κ_local = 0 → r_cmd = k_p · e_ψ_LOS (classical
    LOS); on a circular arc the feedforward κ·u closes the loop without
    a heading-error bias once the LOS aligns.

    Parameters
    ----------
    state : np.ndarray, shape (5,)
        Horizontal state ``[x, y, ψ, u, r]``.
    path : PathCallable
        ``s → (x, y, ψ_tangent, κ_signed)``.
    rng : np.random.Generator or None
        Ignored.
    u_target : float
        Cruise surge command (m/s).
    lookahead : float, default 1.5
        Look-ahead arc-length (m). May be reduced to 0.5 m for a tight-arc
        stress probe.
    k_p_heading : float, default 1.0
        Proportional gain on the LOS heading error.
    frenet : FrenetFrame or None
        Required for the Frenet projection. If absent, falls back to
        pure feedback linearisation (r_cmd = κ_local · u at s=0).
    path_length : float or None
        Path total arc-length L. If supplied, the look-ahead point is
        clamped to ``L − 0.1`` so we never read past the path end.

    Returns
    -------
    (u_cmd, r_cmd) : tuple of float
    """
    del rng  # unused
    u_state = float(state[3])
    psi_state = float(state[2])

    if frenet is not None:
        s, _e_perp, _e_psi = _project_via_frenet(frenet, state)
        # Compute look-ahead arc-length; clamp slightly inside the path end.
        L = float(path_length) if path_length is not None else float(frenet.length)
        s_la = min(s + lookahead, max(L - 0.1, s))
        x_la, y_la, _psi_la, _kappa_la = _path_query(path, s_la)

        # LOS heading to the look-ahead point (Fossen §10.1.1).
        dx = x_la - float(state[0])
        dy = y_la - float(state[1])
        psi_los = math.atan2(dy, dx)
        e_psi_los = _wrap_angle(psi_los - psi_state)

        # Local path curvature for feedback-linearisation feedforward
        # (avoids LOS oscillation on tight arcs).
        _, _, _, kappa_local = _path_query(path, s)
    else:
        # Degraded: no projector → no LOS look-ahead, pure feedforward.
        _, _, _psi_t, kappa_local = _path_query(path, 0.0)
        e_psi_los = 0.0

    r_cmd = kappa_local * u_state + k_p_heading * e_psi_los
    return float(u_target), float(r_cmd)


def controller_LOS(
    *,
    u_target: float,
    lookahead: float = _LOS_LOOKAHEAD_DEFAULT,
    k_p_heading: float = _LOS_KP_HEADING_DEFAULT,
) -> ControllerCallable:
    """Return an LOS-controller callable bound to ``u_target`` + gains.

    Theory cite: Fossen §10.1.1 (line-of-sight guidance, with a
    feedback-linearisation fallback for tight-arc stability).
    """

    def _fn(
        state: np.ndarray,
        path: PathCallable,
        rng: Optional[np.random.Generator] = None,
        **state_dict: Any,
    ) -> Tuple[float, float]:
        return _controller_LOS_impl(
            state, path, rng,
            u_target=u_target, lookahead=lookahead,
            k_p_heading=k_p_heading,
            **state_dict,
        )

    _fn.__name__ = "controller_LOS"
    return _fn


# ---------------------------------------------------------------------------
# Controller 3 — openloop (naive feedforward).
# ---------------------------------------------------------------------------


def _controller_openloop_impl(
    state: np.ndarray,
    path: PathCallable,
    rng: Optional[np.random.Generator],
    *,
    u_target: float,
    frenet: Optional[Any] = None,
    **_unused: Any,
) -> Tuple[float, float]:
    """Naive open-loop feedforward: r_cmd = κ_path(s) · u_target.

    No state feedback. The "controller" simply asks the plant for the
    yaw-rate the path would *need* at the nominal surge. On a straight
    path this commands r_cmd = 0; on a κ-circle it commands the steady-
    state required r. With no feedback, drift from path is uncorrected
    → succeeds in the regime where κ stays well below 1/R_min(u), fails
    immediately past it (controller-free necessity from the OTHER side:
    even open-loop hits the wall).

    Parameters
    ----------
    state : np.ndarray, shape (5,)
        Horizontal state ``[x, y, ψ, u, r]``. Used only to read the
        current arc-length s via Frenet projection (so κ_local tracks
        curvature on curved paths).
    path : PathCallable
        ``s → (x, y, ψ_tangent, κ_signed)``.
    rng : np.random.Generator or None
        Ignored.
    u_target : float
        Cruise surge command (m/s); same value used for the κ·u
        feedforward (per the planner spec).
    frenet : FrenetFrame or None
        Optional. When supplied, ``s`` is queried via projection so
        κ_local tracks the curvature at the *current* arc-length. When
        absent, falls back to κ_local at s=0 (straight-only).

    Returns
    -------
    (u_cmd, r_cmd) : tuple of float
    """
    del rng  # unused
    if frenet is not None:
        s, _e_perp, _e_psi = _project_via_frenet(frenet, state)
        _, _, _, kappa_local = _path_query(path, s)
    else:
        _, _, _, kappa_local = _path_query(path, 0.0)
    r_cmd = kappa_local * float(u_target)
    return float(u_target), float(r_cmd)


def controller_openloop(*, u_target: float) -> ControllerCallable:
    """Return an open-loop-controller callable bound to ``u_target``.

    Theory cite: controller-free necessity (accompanying paper, Sec. 3.1);
    open-loop is the null-hypothesis controller that still hits the C1
    saturation wall.
    """

    def _fn(
        state: np.ndarray,
        path: PathCallable,
        rng: Optional[np.random.Generator] = None,
        **state_dict: Any,
    ) -> Tuple[float, float]:
        return _controller_openloop_impl(
            state, path, rng,
            u_target=u_target,
            **state_dict,
        )

    _fn.__name__ = "controller_openloop"
    return _fn


# ---------------------------------------------------------------------------
# Controller 4 — MPPI (locked stage-01 anchor).
# ---------------------------------------------------------------------------


def make_mppi_controller(
    anchor_dict: Dict[str, Any],
    phi_auv: Any,
    *,
    u_target: float,
    dt: float = 0.01,
    path_length: Optional[float] = None,
) -> ControllerCallable:
    """Wrap ``MPPIController`` with the locked anchor → uniform callable.

    Constructed once per simulation: the returned callable closes over a
    persistent ``MPPIController`` instance whose warm-start nominal
    sequence carries across timesteps within the episode. Because the
    factory is invoked *inside* the parallel worker (the dispatcher calls
    ``get_controller(name, **kwargs)`` per row), no live MPPI closures
    cross the process boundary.

    Anchor consumption rules
    ------------------------
    - ``anchor_dict`` may be either:
        * the *nominal_anchor*-shaped dict (flat ``lambda``, ``Sigma_diag``,
          ``K``, ``H``, ``rollout_dt``, ``cost_w``), OR
        * the nested-anchor dict (``mppi_base`` with ``Sigma_diag_base``
          + top-level ``Sigma_scale``).
      Both shapes are auto-detected and merged.
    - **λ-lock guard**: if the resolved ``λ != 0.3``, raises
      ``AssertionError``. λ=0.3 is the locked value in
      nominal_anchor.yaml; any drift here would contaminate the
      acceptance metrics.

    Parameters
    ----------
    anchor_dict : dict
        Parsed YAML matching either the flat ``nominal_anchor.yaml`` shape
        or the nested ``mppi_base`` + grid-axes shape.
    phi_auv : PhiAUV
        Required for the speed-aware r-cap inside ``step_horizontal``.
    u_target : float
        Cruise surge command (m/s); per-row axis value.
    dt : float, default 0.01
        Outer plant integration step. (NOTE: distinct from MPPI
        ``rollout_dt``, which is read from the anchor.)
    path_length : float, optional
        Forwarded so the MPPI projector knows where to clip s. If None,
        the scenario must wire a FrenetFrame whose ``.length`` matches.

    Returns
    -------
    controller : callable
        ``controller(state, path, rng, **state_dict) → (u_cmd, r_cmd)``
        with a persistent MPPI warm-start across calls.

    Raises
    ------
    AssertionError
        If the resolved λ != 0.3 (λ-lock guard).
    KeyError
        If ``anchor_dict`` is missing both anchor shapes.
    """
    # Late imports — keep import-time cheap for the P/LOS/openloop paths.
    from sim_python.models.auv_3d_decoupled import (
        AUVConfig,
        step_horizontal_vec,
    )
    from sim_python.models.frenet import FrenetFrame
    from mppi.cost import FrenetQuadraticCost
    from mppi.mppi_controller import MPPIController

    # ---- Resolve anchor shape ---------------------------------------------
    # nominal_anchor.yaml puts the locked knobs at the top level; the
    # nested-anchor shape nests under `mppi_base` + applies a per-row
    # Sigma_scale. Support both.
    mppi_base = anchor_dict.get("mppi_base", {}) or {}

    # λ: top-level wins; else mppi_base.lambda; else fail.
    if "lambda" in anchor_dict:
        lam = float(anchor_dict["lambda"])
    elif "lambda" in mppi_base:
        lam = float(mppi_base["lambda"])
    else:
        raise KeyError(
            "anchor_dict missing 'lambda' (neither top-level nor in mppi_base); "
            "expected the stage-01 nominal_anchor.yaml shape"
        )

    # λ-lock guard — λ is locked at 0.3; any drift here would pollute the
    # trackable-rate / sup|e_⊥| budgets.
    assert abs(lam - 0.3) < 1e-9, (
        f"make_mppi_controller lambda-lock guard: anchor λ={lam!r} != 0.3 "
        "(λ is locked at the calibrated value 0.3)"
    )

    # Σ_diag: prefer the explicit flat ``Sigma_diag`` (nominal_anchor.yaml);
    # else compose from ``Sigma_diag_base × Sigma_scale`` (nested-anchor
    # row dict shape).
    if "Sigma_diag" in anchor_dict:
        Sigma_diag = np.asarray(anchor_dict["Sigma_diag"], dtype=np.float64)
    elif "Sigma_diag_base" in mppi_base:
        Sigma_diag_base = np.asarray(mppi_base["Sigma_diag_base"], dtype=np.float64)
        Sigma_scale = float(anchor_dict.get("Sigma_scale", 1.0))
        Sigma_diag = Sigma_diag_base * Sigma_scale
    else:
        raise KeyError(
            "anchor_dict missing both 'Sigma_diag' and 'mppi_base.Sigma_diag_base'"
        )

    K = int(anchor_dict.get("K", mppi_base.get("K", 50)))
    H = int(anchor_dict.get("H", mppi_base.get("H", 20)))
    rollout_dt = float(
        anchor_dict.get("rollout_dt", mppi_base.get("rollout_dt", 0.05))
    )

    # Cost weights: prefer top-level cost_w (nominal_anchor.yaml flat),
    # else mppi_base.cost_w (nested-anchor shape).
    cost_w = anchor_dict.get("cost_w", mppi_base.get("cost_w", {}))
    w_e = float(cost_w.get("e_perp", 10.0))
    w_psi = float(cost_w.get("e_psi", 1.0))
    w_u = float(cost_w.get("u_drift", 0.1))
    w_r = float(cost_w.get("w_r", 0.5))

    # ---- Build plant cfg + cost ------------------------------------------
    auv_cfg = AUVConfig(
        u_max=2.5,
        R_min_table=phi_auv.R_min,
        T_r_table=phi_auv.T_r,
        s95_table=phi_auv.s95,
        theta_ss_table=phi_auv.theta_ss,
    )

    try:
        cost_fn = FrenetQuadraticCost(
            w_e=w_e, w_psi=w_psi, w_u=w_u, w_r=w_r, u_target=u_target,
        )
    except TypeError:  # pragma: no cover
        cost_fn = FrenetQuadraticCost(
            w_e=w_e, w_psi=w_psi, w_u=w_u, u_target=u_target,
        )

    # ---- Build dynamics closure (vectorised) -----------------------------
    def dynamics_fn_vec(
        state_K: np.ndarray, u_K: np.ndarray, dt_: float
    ) -> np.ndarray:
        """K-batched plant for MPPI rollouts; honours the speed-aware r-cap.

        See benign_tracking.dynamics_fn_vec for the parent pattern.
        """
        return step_horizontal_vec(
            state_K, u_K[:, 0], u_K[:, 1], auv_cfg, dt_,
            phi_auv_for_r_cap=phi_auv,
        )

    controller = MPPIController(
        lambda_temperature=lam,
        Sigma=Sigma_diag,
        K=K,
        H=H,
        dynamics_fn=dynamics_fn_vec,
        dt=rollout_dt,
        cost_fn=cost_fn,
        vectorized_rollout=True,
    )

    # Warm-start anchor at (u_target, 0): without this the default zero
    # warm-start collapses surge to 0 for the first ~1 s on the Nomoto
    # plant.
    controller._u_nominal = np.tile(
        np.array([u_target, 0.0], dtype=np.float64), (H, 1)
    )

    # ---- Return uniform-signature wrapper --------------------------------
    def _mppi_call(
        state: np.ndarray,
        path: PathCallable,
        rng: Optional[np.random.Generator] = None,
        *,
        projector: Optional[Callable[[np.ndarray], Tuple[float, float, float]]] = None,
        frenet_cost: Optional[Any] = None,
        **_unused: Any,
    ) -> Tuple[float, float]:
        """Single MPPI tick → ``(u_cmd, r_cmd)``.

        The scenario must pass either a ``projector`` callable
        ``state → (s, e_⊥, e_ψ)`` OR a ``frenet_cost`` FrenetFrame
        instance (the latter is preferred so warm-start of the Newton
        cache is preserved across calls).
        """
        if projector is None:
            if frenet_cost is None:
                # Last-resort projector: build a one-shot FrenetFrame.
                # This is slow (no cache) so callers SHOULD pass one.
                local_frenet = FrenetFrame(
                    path_callable=path,
                    length=float(path_length) if path_length is not None else 1e6,
                )

                def projector(s_arr: np.ndarray) -> Tuple[float, float, float]:
                    pose = (float(s_arr[0]), float(s_arr[1]), float(s_arr[2]))
                    return local_frenet.project(pose)
            else:
                def projector(s_arr: np.ndarray) -> Tuple[float, float, float]:
                    pose = (float(s_arr[0]), float(s_arr[1]), float(s_arr[2]))
                    return frenet_cost.project(pose)

        if rng is None:
            rng = np.random.default_rng()

        u_apply = controller(state, projector, rng=rng)
        # u_apply shape (2,) = [u_cmd, r_cmd].
        return float(u_apply[0]), float(u_apply[1])

    _mppi_call.__name__ = "controller_mppi"
    # Expose the underlying controller for diagnostic introspection.
    _mppi_call._mppi_controller = controller  # type: ignore[attr-defined]
    return _mppi_call


# ---------------------------------------------------------------------------
# Factory dispatch.
# ---------------------------------------------------------------------------


def get_controller(name: str, **kwargs: Any) -> ControllerCallable:
    """Factory returning a controller callable for the C1 sweep dispatch.

    Parameters
    ----------
    name : {"P", "LOS", "openloop", "mppi"}
        Controller string from the sweep yaml ``controller`` axis.
        Case-sensitive (matches the yaml's ``values:`` list).
    **kwargs : Any
        Controller-specific knobs:

        - All: ``u_target: float`` (the per-row cruise target).
        - ``P``: ``k_p``, ``k_d`` (optional).
        - ``LOS``: ``lookahead``, ``k_p_heading`` (optional).
        - ``mppi``: ``anchor_dict: dict`` (REQUIRED — flat
          nominal_anchor.yaml shape OR nested ``mppi_base`` shape),
          ``phi_auv: PhiAUV`` (REQUIRED), ``dt: float`` (optional,
          default 0.01), ``path_length: float`` (optional).

    Returns
    -------
    controller : callable
        ``controller(state, path, rng, **state_dict) → (u_cmd, r_cmd)``.

    Raises
    ------
    ValueError
        If ``name`` is not one of the four registered controllers.
    AssertionError
        If ``name == "mppi"`` and the anchor λ is not 0.3 (λ-lock guard).
    KeyError
        If ``name == "mppi"`` and ``anchor_dict`` / ``phi_auv`` /
        ``u_target`` are missing.

    Theory cite
    -----------
    Factory contract: the controllers axis is a STRING resolved inside
    the parallel worker so no live closures cross the process boundary.
    """
    if name == "P":
        u_target = float(kwargs["u_target"])
        return controller_P(
            u_target=u_target,
            k_p=float(kwargs.get("k_p", _P_KP_DEFAULT)),
            k_d=float(kwargs.get("k_d", _P_KD_DEFAULT)),
        )
    if name == "LOS":
        u_target = float(kwargs["u_target"])
        return controller_LOS(
            u_target=u_target,
            lookahead=float(kwargs.get("lookahead", _LOS_LOOKAHEAD_DEFAULT)),
            k_p_heading=float(
                kwargs.get("k_p_heading", _LOS_KP_HEADING_DEFAULT)
            ),
        )
    if name == "openloop":
        u_target = float(kwargs["u_target"])
        return controller_openloop(u_target=u_target)
    if name == "mppi":
        if "anchor_dict" not in kwargs:
            raise KeyError(
                "get_controller('mppi', ...): anchor_dict is required "
                "(load from sim_python/configs/nominal_anchor.yaml)"
            )
        if "phi_auv" not in kwargs:
            raise KeyError(
                "get_controller('mppi', ...): phi_auv is required for "
                "the speed-aware r-cap (stage 01 T-2 contract)"
            )
        if "u_target" not in kwargs:
            raise KeyError(
                "get_controller('mppi', ...): u_target is required "
                "(per-row axis value)"
            )
        return make_mppi_controller(
            anchor_dict=kwargs["anchor_dict"],
            phi_auv=kwargs["phi_auv"],
            u_target=float(kwargs["u_target"]),
            dt=float(kwargs.get("dt", 0.01)),
            path_length=kwargs.get("path_length"),
        )
    raise ValueError(
        f"unknown controller name {name!r}; expected one of "
        "{'P', 'LOS', 'openloop', 'mppi'}"
    )


# ---------------------------------------------------------------------------
# Module __main__ smoke: each of the 4 controllers instantiates and returns
# finite (u_cmd, r_cmd) on a dummy state.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from pathlib import Path
    import yaml

    from sim_python.models.frenet import FrenetFrame, straight_path
    from sim_python.models.phi_auv import PhiAUV

    REPO_ROOT = Path(__file__).resolve().parents[2]

    # Build a straight test path.
    L = 30.0
    path_cb = straight_path(L)
    frenet = FrenetFrame(path_callable=path_cb, length=L)
    # Dummy state: midway along path, slight lateral offset.
    state = np.array([10.0, 0.05, 0.01, 1.5, 0.0], dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(42))

    print("[controller_zoo smoke] testing 4 controllers on dummy state")
    print(f"  state = {state}")

    # --- P ---
    p_ctrl = get_controller("P", u_target=1.5)
    u_cmd_P, r_cmd_P = p_ctrl(state, path_cb, rng, frenet=frenet)
    print(f"  P:        u_cmd={u_cmd_P:+.4f}, r_cmd={r_cmd_P:+.6f}")
    assert np.isfinite(u_cmd_P) and np.isfinite(r_cmd_P), "P controller non-finite"

    # --- LOS ---
    los_ctrl = get_controller("LOS", u_target=1.5)
    u_cmd_L, r_cmd_L = los_ctrl(
        state, path_cb, rng, frenet=frenet, path_length=L,
    )
    print(f"  LOS:      u_cmd={u_cmd_L:+.4f}, r_cmd={r_cmd_L:+.6f}")
    assert np.isfinite(u_cmd_L) and np.isfinite(r_cmd_L), "LOS controller non-finite"

    # --- openloop ---
    ol_ctrl = get_controller("openloop", u_target=1.5)
    u_cmd_O, r_cmd_O = ol_ctrl(state, path_cb, rng, frenet=frenet)
    print(f"  openloop: u_cmd={u_cmd_O:+.4f}, r_cmd={r_cmd_O:+.6f}")
    assert np.isfinite(u_cmd_O) and np.isfinite(r_cmd_O), "openloop non-finite"
    # On a straight path, openloop must command r_cmd ≈ 0 (κ = 0).
    assert abs(r_cmd_O) < 1e-9, f"openloop on straight: r_cmd={r_cmd_O} != 0"

    # --- mppi ---
    anchor_path = REPO_ROOT / "sim_python" / "configs" / "nominal_anchor.yaml"
    if anchor_path.exists():
        with open(anchor_path, "r") as f:
            anchor_dict = yaml.safe_load(f)
        phi = PhiAUV()
        # Use small K to keep smoke wall-time short.
        anchor_smoke = dict(anchor_dict)
        anchor_smoke["K"] = 30  # speed up smoke; production sweep keeps K=50
        anchor_smoke["H"] = 10
        mppi_ctrl = get_controller(
            "mppi",
            u_target=1.5,
            anchor_dict=anchor_smoke,
            phi_auv=phi,
            path_length=L,
        )
        u_cmd_M, r_cmd_M = mppi_ctrl(
            state, path_cb, rng, frenet_cost=frenet,
        )
        print(f"  mppi:     u_cmd={u_cmd_M:+.4f}, r_cmd={r_cmd_M:+.6f}")
        assert np.isfinite(u_cmd_M) and np.isfinite(r_cmd_M), "MPPI non-finite"

        # λ-lock guard: confirm it raises on a mis-locked anchor.
        bad_anchor = dict(anchor_smoke)
        bad_anchor["lambda"] = 1.0
        try:
            get_controller(
                "mppi", u_target=1.5,
                anchor_dict=bad_anchor, phi_auv=phi, path_length=L,
            )
            raise AssertionError("expected AssertionError on λ=1.0 anchor")
        except AssertionError as e:
            if "lambda-lock guard" in str(e):
                print(f"  lambda-lock guard caught λ=1.0 anchor: OK")
            else:
                raise
    else:
        print(f"  mppi: SKIPPED (anchor file {anchor_path} missing)")

    # Negative test: unknown controller name.
    try:
        get_controller("PID")
        raise AssertionError("expected ValueError on unknown controller")
    except ValueError as e:
        print(f"  unknown-name guard: OK ({e})")

    print("[controller_zoo smoke] PASS — 4 controllers all finite")
