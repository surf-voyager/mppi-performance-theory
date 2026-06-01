"""C1 vertical probe scenario — γ_path sweep at fixed RPM testing the pitch cap.

Vertical channel of the C1 probe: the vehicle is commanded to track a
constant flight-path angle ``γ_path`` over ``t_end`` seconds via the
vertical Nomoto-style pitch integration (``step_vertical``). The plant
enforces a hard pitch cap ``|θ| ≤ PITCH_CAP_RAD = π/6 = 30°`` (accompanying
paper, Sec. 2.1, 3.1) so the achievable flight-path angle satisfies

    γ_max(rpm) = θ_max - α(rpm) ≤ π/6 - α(rpm)

For ``γ_path ≤ γ_max(rpm)`` the vehicle tracks (achieved γ ≈ commanded);
for ``γ_path > γ_max(rpm)`` the pitch saturates at the cap and the achieved
γ is bounded by ``γ_max(rpm)`` regardless of the command — the vertical
analog of the horizontal C1 wall.

Theory cites
------------
- Pitch cap (30°) and the γ_max = θ_ss − α derivation (accompanying paper,
  Sec. 2.1, 3.1).

Pure scenario function: no I/O, deterministic given ``(γ_path, rpm, seed)``.
Mirrors the ``benign_tracking.simulate_benign`` return-dict pattern so the
MC dispatcher (``sim_python.mc.dispatcher``) can ingest rows uniformly.
"""

from __future__ import annotations

import time
from typing import Any, Dict

import numpy as np

from sim_python.models.auv_3d_decoupled import (
    AUVConfig,
    PITCH_CAP_RAD,
    step_vertical,
)
from sim_python.models.phi_auv import PhiAUV


# ---------------------------------------------------------------------------
# Saturation / failure thresholds (pitch cap).
# ---------------------------------------------------------------------------

# A trajectory is flagged "pitch saturated" if its max |θ| reaches within
# this many degrees of the 30° cap. 0.5° leaves headroom for ramp-up
# transients while still flagging steady-state saturation cleanly.
_PITCH_SAT_TOL_DEG: float = 0.5

# A trajectory is flagged "vertical_failure" if the achieved-γ envelope
# deviates from the commanded γ by more than this many degrees.
_GAMMA_FAIL_TOL_DEG: float = 1.0

# Horizontal surge held constant for the vertical probe (vertical channel
# only kinematically affects z = -u·sin(θ)). The C1 vertical wall is a
# pitch-channel wall; horizontal u just sets the depth-trajectory scale.
_HORIZONTAL_U: float = 1.5


def simulate_c1_vertical_probe(
    gamma_path_deg: float,
    rpm: int,
    seed: int,
    phi_auv: PhiAUV,
    t_end: float = 30.0,
    dt: float = 0.01,
) -> Dict[str, Any]:
    """C1 vertical probe — γ_path sweep at fixed RPM testing the pitch cap.

    The vehicle is commanded to track a constant flight-path angle
    ``γ_path_deg`` (interpreted as ``θ_cmd = γ_path + α(rpm)`` so that in
    the absence of saturation the steady-state γ = θ - α matches the
    command). The vertical Nomoto-style θ integration with hard cap 30°
    (accompanying paper, Sec. 2.1, 3.1) limits achievable γ = θ - α(rpm).

    For ``γ_path ≤ γ_max(rpm)``, the vehicle tracks (achieved γ ≈ commanded).
    For ``γ_path > γ_max(rpm)``, θ saturates at 30°; achieved γ caps at
    ``γ_max(rpm)`` regardless of command. This is the vertical analog of
    the horizontal C1 wall.

    Parameters
    ----------
    gamma_path_deg : float
        Commanded flight-path angle (deg).
    rpm : int
        Fixed propeller RPM; selects α(rpm) and θ_ss(rpm) from Φ_AUV.
    seed : int
        Explicit seed for ``np.random.Generator(np.random.PCG64(seed))``.
        Constructed for parity with other scenarios even though the vertical
        probe is deterministic (no MPPI sampling on the vertical channel).
    phi_auv : PhiAUV
        Φ_AUV instance exposing ``theta_ss(rpm)`` and ``gamma_max(rpm)``;
        α(rpm) is recovered as ``α = θ_ss(rpm) − γ_max(rpm)``.
    t_end : float, default 30.0
        Episode duration (s).
    dt : float, default 0.01
        Integration step (s).

    Returns
    -------
    result : dict
        Keys:
        - ``gamma_path_deg_commanded`` (float).
        - ``rpm`` (int).
        - ``seed`` (int).
        - ``max_achieved_theta_deg`` (float) — max θ in deg over the run.
        - ``max_achieved_gamma_deg`` (float) — max (θ − α) in deg over the run.
        - ``pitch_saturation_flag`` (bool) — True if max θ within
          ``_PITCH_SAT_TOL_DEG`` of the 30° cap.
        - ``vertical_failure_flag`` (bool) — True if achieved γ envelope
          deviates from commanded γ by more than ``_GAMMA_FAIL_TOL_DEG``.
        - ``runtime_s`` (float).
        - ``status`` (str) — ``"ok"`` or ``"nan_state"``.

    Theory cite
    -----------
    Pitch cap and the γ_max = θ_ss − α derivation (accompanying paper,
    Sec. 2.1, 3.1).
    """
    # ---- 1. Resolve α(rpm) from Φ_AUV -------------------------------------
    # θ_ss(rpm) is the (capped) steady-state pitch; γ_max(rpm) = θ_ss − α;
    # invert to obtain α. Reading α this way also picks up the pitch cap on
    # θ_ss so the smoke matches the empirical envelope.
    theta_ss_rad = float(phi_auv.theta_ss(rpm))
    gamma_max_rad = float(phi_auv.gamma_max(rpm))
    alpha_rad = theta_ss_rad - gamma_max_rad

    gamma_path_rad = float(np.deg2rad(gamma_path_deg))
    # Map commanded γ to a θ command via the kinematic relation γ = θ − α.
    # The plant clips θ_cmd to ±PITCH_CAP_RAD internally; we deliberately
    # do NOT pre-clip here so the saturation flag captures over-commands
    # honestly (belt-and-suspenders).
    theta_cmd_rad = gamma_path_rad + alpha_rad

    # ---- 2. Plant config (no horizontal-curvature coupling needed) --------
    cfg = AUVConfig(
        u_max=2.5,
        R_min_table=phi_auv.R_min,
        T_r_table=phi_auv.T_r,
        s95_table=phi_auv.s95,
        theta_ss_table=phi_auv.theta_ss,
    )

    # Explicit Generator (never None) — kept even though vertical Nomoto is
    # deterministic, for consistency with other scenarios spawned through
    # the same MC dispatcher.
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    _ = rng  # unused; declared for the contract.

    # ---- 3. Closed-loop integration ---------------------------------------
    n_steps = int(round(t_end / dt))
    state_vert = np.array([0.0, 0.0], dtype=np.float64)  # [z, theta]
    theta_history = np.full(n_steps, np.nan, dtype=np.float64)
    status = "ok"

    t_run_0 = time.perf_counter()
    for k in range(n_steps):
        state_vert = step_vertical(
            state_vert,
            theta_cmd=theta_cmd_rad,
            cfg=cfg,
            dt=dt,
            u=_HORIZONTAL_U,
        )
        if not np.all(np.isfinite(state_vert)):
            status = "nan_state"
            break
        theta_history[k] = state_vert[1]
    runtime_s = time.perf_counter() - t_run_0

    # ---- 4. Reduce ---------------------------------------------------------
    finite_theta = theta_history[np.isfinite(theta_history)]
    if finite_theta.size == 0:
        max_theta_deg = float("nan")
        max_gamma_deg = float("nan")
    else:
        # For γ_path ≥ 0 the trajectory rises monotonically toward θ_cmd
        # capped at PITCH_CAP_RAD; for γ_path < 0 the relevant extremum is
        # the negative peak. We take the signed extremum that matches the
        # command direction (max for γ_path ≥ 0, min otherwise) so the
        # "max achieved" semantics line up with the smoke below.
        if gamma_path_deg >= 0.0:
            theta_extremum_rad = float(np.max(finite_theta))
        else:
            theta_extremum_rad = float(np.min(finite_theta))
        max_theta_deg = float(np.rad2deg(theta_extremum_rad))
        max_gamma_deg = float(np.rad2deg(theta_extremum_rad - alpha_rad))

    # Pitch saturation: |θ_extremum| within tol of the 30° cap.
    pitch_saturation_flag = bool(
        np.isfinite(max_theta_deg)
        and abs(max_theta_deg) >= (np.rad2deg(PITCH_CAP_RAD) - _PITCH_SAT_TOL_DEG)
    )
    # Vertical failure: achieved γ envelope deviates from commanded γ.
    vertical_failure_flag = bool(
        not np.isfinite(max_gamma_deg)
        or abs(max_gamma_deg - gamma_path_deg) > _GAMMA_FAIL_TOL_DEG
    )

    return {
        "gamma_path_deg_commanded": float(gamma_path_deg),
        "rpm": int(rpm),
        "seed": int(seed),
        "max_achieved_theta_deg": float(max_theta_deg),
        "max_achieved_gamma_deg": float(max_gamma_deg),
        "pitch_saturation_flag": pitch_saturation_flag,
        "vertical_failure_flag": vertical_failure_flag,
        "runtime_s": float(runtime_s),
        "status": status,
    }


# ---------------------------------------------------------------------------
# Dispatcher entry (sim_python.mc.dispatcher contract).
# ---------------------------------------------------------------------------
def simulate_for_dispatcher(
    anchor_yaml_dict: dict,
    phi_auv,
    seed: int,
) -> dict:
    """Dispatcher-compatible entry: unpacks anchor dict → vertical probe.

    Also injects schema NaN placeholders (no MPPI in the vertical channel)
    so the STAGE_01_COLUMNS validator passes.
    """
    import numpy as _np
    result = simulate_c1_vertical_probe(
        gamma_path_deg=float(anchor_yaml_dict["gamma_path_deg"]),
        rpm=int(anchor_yaml_dict["rpm"]),
        seed=int(seed),
        phi_auv=phi_auv,
        t_end=float(anchor_yaml_dict.get("sim", {}).get("t_end", 30.0)),
        dt=float(anchor_yaml_dict.get("sim", {}).get("dt", 0.01)),
    )
    # Schema placeholders (the vertical probe has no MPPI).
    for k in ("lambda", "Sigma_scale", "sup_e_perp", "median_e_perp_abs",
              "mppi_latency_p50", "mppi_latency_p90", "mppi_latency_mean",
              "final_x", "final_y", "final_psi", "mppi_cost_std_mean"):
        result.setdefault(k, float("nan"))
    for k in ("K", "H"):
        result.setdefault(k, -1)
    for k in ("collision_flag", "lost_flag"):
        result.setdefault(k, False)
    result.setdefault("n_steps", 0)
    result.setdefault("n_nan", 0)
    result.setdefault("anchor_hash", "")
    return result


# ---------------------------------------------------------------------------
# Module __main__ smoke.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    phi = PhiAUV()

    # Safe: γ_path = 10° at RPM=700 (γ_max@700 ≈ 21.5° after the pitch cap).
    r1 = simulate_c1_vertical_probe(10.0, 700, 42, phi)
    print(
        f"safe:   γ_cmd=10°,  achieved_γ={r1['max_achieved_gamma_deg']:+.2f}°, "
        f"θ={r1['max_achieved_theta_deg']:+.2f}°, "
        f"sat={r1['pitch_saturation_flag']}, fail={r1['vertical_failure_flag']}"
    )

    # Failure: γ_path = 35° (above 30° pitch cap → γ saturates at γ_max(700)).
    r2 = simulate_c1_vertical_probe(35.0, 700, 42, phi)
    print(
        f"fail:   γ_cmd=35°,  achieved_γ={r2['max_achieved_gamma_deg']:+.2f}°, "
        f"θ={r2['max_achieved_theta_deg']:+.2f}°, "
        f"sat={r2['pitch_saturation_flag']}, fail={r2['vertical_failure_flag']}"
    )

    # Acceptance: safe smoke must track γ=10° within 1°; failure smoke must
    # saturate (sat=True) and fail (fail=True).
    assert r1["status"] == "ok", f"safe status: {r1['status']}"
    assert r2["status"] == "ok", f"fail status: {r2['status']}"
    assert not r1["vertical_failure_flag"], (
        f"safe γ=10° should track within 1°; got "
        f"achieved={r1['max_achieved_gamma_deg']:.2f}°"
    )
    assert r2["pitch_saturation_flag"], (
        f"failure γ=35° should saturate pitch at 30°; got "
        f"θ={r2['max_achieved_theta_deg']:.2f}°"
    )
    assert r2["vertical_failure_flag"], (
        f"failure γ=35° should not track within 1°; got "
        f"achieved={r2['max_achieved_gamma_deg']:.2f}°"
    )
    print("[c1_vertical_probe smoke] PASS")
