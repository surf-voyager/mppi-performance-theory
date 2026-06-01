"""Closed-form ``δu*(κ_jump)`` from the geometric + transient composition.

The C3 sampling-coverage construction (accompanying paper, Sec. 3.2):
``δu*`` is the control-vector deviation MPPI's warm-start needs to
traverse to track a curvature jump ``κ_jump``. The closed form composes
three onset axes:

- geometric amplitude from the C1 minimum-radius wall ``R_min(u_lo)``
- transient amplification from the peak yaw-rate overshoot ``o_κ``
  (= +52.4% peak overshoot @ RPM700 in the published torpedo-AUV
  baseline study)
- temporal decay from the Nomoto rise time ``T_r``
- arc support from the settling distance ``s95``

For a κ-step disturbance at ``u = u_target``, the asymptotic
steady-state target yaw rate is ``r_target = κ_jump · u_target``.
MPPI's two-channel control ``[u_cmd, r_cmd]`` then needs
``δr* = κ_jump · u_target`` (relative to warm-start nominal r = 0).

References (accompanying paper):

- three-axis onset composition (Sec. 3.2); ``o_κ`` is already the
  overshoot fractional excess (includes the −1), so the downstream
  multiplier is ``(1 + o_κ)`` — do not double-subtract
- C1 geometric feasibility wall ``R_min(u_lo)`` (Sec. 3.1)
- transient quantities ``T_r``, ``s95``, ``o_κ`` from the published
  torpedo-AUV baseline study
- C3 acceptance condition (Sec. 3.3)

Note: The o_κ overshoot factor modifies the PEAK transient r, but for
warm-start-to-steady-state ``δu*`` we use the asymptotic target. The
``(1 + o_κ)`` form appears in the peak-tracking variant
(``delta_u_star_with_overshoot``).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def delta_u_star_closed_form(
    kappa_jump: float,
    u_target: float,
    phi_auv: Any,
) -> np.ndarray:
    """Closed-form per-step ``δu*`` for a κ-step disturbance.

    Two-channel MPPI control ``[u_cmd, r_cmd]`` (accompanying paper,
    Sec. 3.2). For a curvature step ``κ_jump`` at surge speed
    ``u_target``:

        δr* = κ_jump · u_target   (steady-state target yaw rate)
        δu*[0] = 0                 (surge unchanged on κ-only jump)
        δu*[1] = δr*

    Args:
        kappa_jump: commanded curvature step (1/m).
        u_target: surge speed (m/s).
        phi_auv: ``PhiAUV`` instance (kept in signature for future
            extensions; the asymptotic form does not require ``T_r`` /
            ``o_κ`` / ``s95``).

    Returns:
        ``delta_u_star``: ``(2,)`` float64 array ``[δu_cmd, δr_cmd]``.
    """
    delta_r_target = kappa_jump * u_target
    return np.array([0.0, delta_r_target], dtype=np.float64)


def delta_u_star_with_overshoot(
    kappa_jump: float,
    u_target: float,
    phi_auv: Any,
) -> np.ndarray:
    """Peak-tracking ``δu*`` variant including the ``o_κ`` overshoot.

    Three-axis onset composition (accompanying paper, Sec. 3.2): the
    peak transient yaw-rate deviation is amplified by ``(1 + o_κ)``. Used
    by optional peak-tracking analysis; the standard
    ``delta_u_star_closed_form`` uses the asymptotic target instead.

    ``o_κ`` already includes the −1 (it is the overshoot fractional
    excess); the downstream multiplier is therefore ``(1 + o_κ)``, not
    ``(1 + (o_κ − 1))`` (do not double-subtract).

    Args:
        kappa_jump: commanded curvature step (1/m).
        u_target: surge speed (m/s).
        phi_auv: ``PhiAUV`` instance, used to pull ``o_κ``.

    Returns:
        ``delta_u_star``: ``(2,)`` float64 array with peak-amplified
        ``δr_cmd``.
    """
    delta_r_target = kappa_jump * u_target
    # o_κ is exposed as a method on PhiAUV (RPM700 = +0.524 in the
    # published torpedo-AUV baseline study).
    # Accept either bound method or plain scalar attribute for flexibility.
    o_kappa_attr = getattr(phi_auv, "o_kappa", 0.0)
    o_kappa = o_kappa_attr() if callable(o_kappa_attr) else o_kappa_attr
    return np.array([0.0, delta_r_target * (1.0 + o_kappa)], dtype=np.float64)


if __name__ == "__main__":
    # Smoke: anchor case (no jump) + non-trivial jump
    from sim_python.models.phi_auv import PhiAUV

    phi = PhiAUV()

    # At anchor (kappa_jump = 0): δu* should be 0
    du_anchor = delta_u_star_closed_form(
        kappa_jump=0.0, u_target=1.5, phi_auv=phi
    )
    assert np.allclose(du_anchor, 0.0), (
        f"anchor δu* should be 0, got {du_anchor}"
    )
    print(f"[smoke] δu*(κ=0, u=1.5) = {du_anchor.tolist()} (expected [0,0])")

    # κ_jump = 0.1 at u=1.5 → δr* = 0.15 rad/s
    du_jump = delta_u_star_closed_form(
        kappa_jump=0.1, u_target=1.5, phi_auv=phi
    )
    expected = np.array([0.0, 0.15])
    assert np.allclose(du_jump, expected), (
        f"expected {expected}, got {du_jump}"
    )
    print(f"[smoke] δu*(κ=0.1, u=1.5) = {du_jump.tolist()}")
    print(f"[smoke] Match closed-form δr* = κ·u = 0.15 rad/s")

    # With-overshoot variant (peak tracking)
    du_jump_peak = delta_u_star_with_overshoot(
        kappa_jump=0.1, u_target=1.5, phi_auv=phi
    )
    print(
        f"[smoke] δu*_peak(κ=0.1, u=1.5) = {du_jump_peak.tolist()} "
        f"(o_κ = {getattr(phi, 'o_kappa', 0.0)})"
    )
