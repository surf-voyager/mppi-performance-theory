"""T1-T6 — skeleton pytest gate.

Test tasks:

| T1 | test_phi_auv_loads                          | Phi_AUV 8 queries finite + R_min(1.5) within 5% of anchor 7.20 m    |
| T2 | test_auv_step_straight                      | 30 s straight-run via step_horizontal → |x−45| < 1, |psi| < 0.01    |
| T3 | test_auv_pitch_cap                          | step_vertical with theta_cmd=40° → max θ ≤ 30° + 1e-3 (pitch cap)   |
| T4 | test_frenet_projection_straight             | Straight path → e_⊥ ≈ 0.001, s ≈ 10, e_ψ ≈ 0 (analytic, 1e-6/1e-9)  |
| T5 | test_mppi_runs                              | K=100 H=20 single-step shape=(2,) finite + latency < 50 ms (warm)   |
| T6 | test_mppi_warm_start_preserves_when_perfect_match | Toy 1-axis tracking proxy: e_⊥ < 0.1 m after 1 s transient    |

Conventions:
- Each test docstring cites the theory section + Eq it gates.
- T5/T6 carry `@pytest.mark.theory` (direct theory bound).
- Fixtures `rng`, `phi_auv` come from `conftest.py`.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# T1 — Phi_AUV 8-query smoke + R_min(1.5) anchor check
# ---------------------------------------------------------------------------


def test_phi_auv_loads(phi_auv):
    """Phi_AUV 8 queries finite + |R_min(1.5) − 7.20|/7.20 < 5%.

    Theory cite: the published torpedo-AUV baseline study (Phi_AUV
    8-component definition) + anchor R_min(u_900) = 7.20 m. The 5%
    tolerance is the cross-validation envelope (≤ 0.06% measured, 5% slack
    for the linear inversion v_turn(RPM) → R_min interpolation).
    """
    u_sample = 1.5  # m/s ≈ turn-table u_900 = 1.361 m/s after zeta_turn≈0.90
    rpm_sample = 700.0  # vertical-channel anchor RPM

    queries = {
        "v_ss(700)": phi_auv.v_ss(rpm_sample),
        "v_max()": phi_auv.v_max(),
        "R_min(1.5)": phi_auv.R_min(u_sample),
        "kappa_max(1.5)": phi_auv.kappa_max(u_sample),
        "T_r(1.5)": phi_auv.T_r(u_sample),
        "s95(1.5)": phi_auv.s95(u_sample),
        "o_kappa()": phi_auv.o_kappa(),
        "theta_ss(700)": phi_auv.theta_ss(rpm_sample),
        "gamma_max(700)": phi_auv.gamma_max(rpm_sample),
    }
    for name, val in queries.items():
        assert np.isfinite(val), f"Phi_AUV.{name} returned non-finite: {val}"

    # R_min(1.5) anchor — published baseline verified anchor 7.20 m.
    R_target = 7.20
    R_actual = queries["R_min(1.5)"]
    rel_err = abs(R_actual - R_target) / R_target
    assert rel_err < 0.05, (
        f"R_min(1.5) = {R_actual:.4f} m vs baseline anchor 7.20 m "
        f"(rel_err = {rel_err:.4%} >= 5%); accompanying paper, Sec. 3.1 violated."
    )


# ---------------------------------------------------------------------------
# T2 — Horizontal straight-run (Nomoto + kinematics)
# ---------------------------------------------------------------------------


def test_auv_step_straight():
    """Straight 30 s run at u_cmd=1.5, r_cmd=0 → |x_final − 45.0| < 1.0, |ψ| < 1e-2.

    Theory cite: accompanying paper Sec. 2.1 (kinematics degenerate to
    x_dot=u, y_dot=0, ψ_dot=r=0 on a straight path). x = u · t =
    1.5 m/s · 30 s = 45.0 m is a closed-form identity; 1 m tolerance covers
    the first-order surge rise (τ_u ≈ 0.5 s, 99% rise by 2.5 s) plus RK4
    truncation noise.
    """
    from sim_python.models.auv_3d_decoupled import AUVConfig, step_horizontal

    cfg = AUVConfig()
    dt = 0.01
    n_steps = int(30.0 / dt)  # 3000 steps

    state = np.array([0.0, 0.0, 0.0, 1.5, 0.0])  # already at u_target
    for _ in range(n_steps):
        state = step_horizontal(state, u_cmd=1.5, r_cmd=0.0, cfg=cfg, dt=dt)

    x_final, y_final, psi_final = state[0], state[1], state[2]
    assert np.all(np.isfinite(state)), f"NaN in final state: {state}"
    assert abs(x_final - 45.0) < 1.0, (
        f"x_final = {x_final:.4f} m vs expected 45.0 m "
        f"(|Δx| = {abs(x_final - 45.0):.4f} >= 1.0 m); "
        f"accompanying paper, Sec. 2 straight-run identity violated."
    )
    assert abs(psi_final) < 0.01, (
        f"psi_final = {psi_final:.6f} rad >= 0.01 rad (no commanded yaw); "
        f"accompanying paper, Sec. 2 ψ_dot = r = 0 violated."
    )


# ---------------------------------------------------------------------------
# T3 — Pitch hard cap (D14, 30°)
# ---------------------------------------------------------------------------


def test_auv_pitch_cap():
    """Commanded θ=40° → max θ(t) ≤ 30° + 1e-3 rad over 10 s integration.

    Theory cite: accompanying paper Sec. 2.1 (pitch ≤ 30° hard cap) +
    Sec. 3.1 C1 vertical. The cap is deterministic; 1 mrad is pure
    floating-point tolerance (RK4 numerical noise on the saturated step).
    """
    from sim_python.models.auv_3d_decoupled import AUVConfig, step_vertical

    cfg = AUVConfig()
    dt = 0.01
    n_steps = int(10.0 / dt)
    theta_cmd = np.deg2rad(40.0)  # over-cap command

    vstate = np.array([0.0, 0.0])  # (z, theta) = (0, 0)
    theta_peak = 0.0
    for _ in range(n_steps):
        vstate = step_vertical(vstate, theta_cmd=theta_cmd, cfg=cfg, dt=dt)
        theta_peak = max(theta_peak, abs(vstate[1]))

    cap = np.deg2rad(30.0)
    assert theta_peak <= cap + 1e-3, (
        f"|θ|_peak = {theta_peak:.6f} rad ({np.rad2deg(theta_peak):.4f}°) "
        f"exceeds 30° + 1 mrad cap; accompanying paper, Sec. 2.1 pitch cap violated."
    )


# ---------------------------------------------------------------------------
# T4 — Frenet projection on a straight path
# ---------------------------------------------------------------------------


def test_frenet_projection_straight():
    """Straight path + vehicle at (10, 0.001, 0) → e_⊥ ≈ 0.001, s ≈ 10, e_ψ ≈ 0.

    Theory cite: accompanying paper Sec. 2.1 (Frenet projection definition —
    foot of perpendicular from world position to path tangent line). Analytic
    solution for a +x straight path is s = x_w, e_⊥ = y_w, e_ψ = ψ_w;
    tolerances 1 µm on positions and 1 nrad on heading are pure float64
    epsilons.
    """
    from sim_python.models.frenet import FrenetFrame, straight_path

    L = 30.0
    frame = FrenetFrame(path_callable=straight_path(L), length=L)
    s, e_perp, e_psi = frame.project((10.0, 0.001, 0.0))

    assert abs(e_perp - 0.001) < 1e-6, (
        f"e_⊥ = {e_perp:.9f}, expected ≈ 0.001 (|Δ|={abs(e_perp - 0.001):.2e} ≥ 1e-6); "
        f"accompanying paper, Sec. 2.2 projection violated."
    )
    assert abs(s - 10.0) < 1e-6, (
        f"s = {s:.9f}, expected ≈ 10.0 (|Δ|={abs(s - 10.0):.2e} ≥ 1e-6); "
        f"accompanying paper, Sec. 2.2 foot-of-perpendicular violated."
    )
    assert abs(e_psi) < 1e-9, (
        f"e_ψ = {e_psi:.3e}, expected ≈ 0 (|Δ|={abs(e_psi):.2e} ≥ 1e-9); "
        f"accompanying paper, Sec. 2.2 heading-error definition violated."
    )


# ---------------------------------------------------------------------------
# T5 — MPPI single-step smoke + latency budget
# ---------------------------------------------------------------------------


@pytest.mark.theory
def test_mppi_runs(rng):
    """MPPI K=100 H=20: u_apply.shape=(2,), finite, mean wall-time ≤ 50 ms.

    Theory cite: accompanying paper Sec. 2.2 (classical free-energy MPPI
    K-rollouts → softmax → first-action). Latency bound 50 ms reflects the
    20 Hz real-time control loop demand (≤ 50 ms/step on CPU).

    To account for numba JIT warm-up, the FIRST call is dropped as warm-up
    and the mean is taken over the next 10 timed calls.
    """
    from mppi.cost import FrenetQuadraticCost, straight_path_projector
    from mppi.mppi_controller import MPPIController

    # Toy 1-step dynamics: only u/r channels evolve
    # (state = (x, y, ψ, u, r); the controller's two outputs feed those).
    def toy_dynamics(state, u_cmd, dt):
        s_next = state.copy()
        s_next[3] += u_cmd[0] * dt  # surge channel
        s_next[4] += u_cmd[1] * dt  # yaw-rate channel
        # Minimal kinematic update so the Frenet cost is non-trivial.
        s_next[0] += s_next[3] * np.cos(s_next[2]) * dt
        s_next[1] += s_next[3] * np.sin(s_next[2]) * dt
        s_next[2] += s_next[4] * dt
        return s_next

    ctrl = MPPIController(
        lambda_temperature=1.0,
        Sigma=np.array([0.1, 0.5]),  # diagonal (anchor scale)
        K=100,
        H=20,
        dynamics_fn=toy_dynamics,
        dt=0.05,
        cost_fn=FrenetQuadraticCost(w_e=10.0, w_psi=1.0, w_u=0.1, u_target=1.5),
    )
    path_proj = straight_path_projector(length=30.0)
    state = np.array([0.0, 0.0, 0.0, 1.5, 0.0])

    # Shape + finite check (first call also serves as warm-up).
    u_apply = ctrl(state, path_proj, rng=rng)
    assert u_apply.shape == (2,), f"u_apply.shape = {u_apply.shape}, expected (2,)"
    assert np.all(np.isfinite(u_apply)), f"u_apply has NaN/Inf: {u_apply}"

    # Latency: drop the first (warm-up) call already done, time next 10.
    times_ms = []
    for _ in range(10):
        ctrl.reset()  # clean warm-start so each step is comparable
        t0 = time.perf_counter()
        u = ctrl(state, path_proj, rng=rng)
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        times_ms.append(elapsed_ms)
        assert np.all(np.isfinite(u)), f"NaN/Inf in u_apply: {u}"

    mean_ms = float(np.mean(times_ms))
    assert mean_ms <= 50.0, (
        f"MPPI single-step mean wall-time = {mean_ms:.2f} ms over 10 calls "
        f"(per-call ms = {[round(t, 2) for t in times_ms]}); "
        f"exceeds the 50 ms real-time budget (20 Hz x 2)."
    )


# ---------------------------------------------------------------------------
# T6 — Warm-start tracking under perfect internal model (toy proxy)
# ---------------------------------------------------------------------------


@pytest.mark.theory
def test_mppi_warm_start_preserves_when_perfect_match(rng):
    """Toy 1-axis tracking proxy: max|e_⊥(t)| < 0.1 m after t > 1 s transient.

    Theory cite: accompanying paper Sec. 3.4 ε_track + Sec. 5 reduced-order
    "internal model = truth by construction → C3 isolation". The 0.1 m
    bound is the engineering allowed steady-state tracking error
    (≈ 1.4% of 2·R_min).

    Honest scope: this skeleton step does NOT yet have a Frenet-wrapped
    closed loop. This test exercises MPPI logic with a deterministic toy
    dynamics + simple straight-path projector, starting from 5 cm cross
    track. The transient may exceed 0.1 m in the first second (sampling
    bootstrapping); the assertion is on the post-1 s envelope.

    This validates **MPPI bookkeeping**, not the full closed-loop ε_track —
    the full test reappears once the AUV/Frenet stack is wired.

    Note on controller internal `dt`: the (K=100, H=20, λ=1.0,
    Σ=diag([0.1, 0.5])) parameters are fixed but the rollout `dt` is free.
    The toy dynamics treats `u_cmd` as accelerations (integrator cascade
    on the surge/yaw-rate channels) so the natural Frenet error
    time-constant is O(1 s). We therefore set the controller's internal
    `dt = 0.05 s` (H·dt = 1 s preview ≈ τ_e) so the MPPI rollouts span
    enough horizon to anticipate the cross-track correction (matches T5).
    The outer simulation loop still runs at `dt_sim = 0.01 s` (500 control
    steps over 5 s).
    """
    from mppi.cost import FrenetQuadraticCost, straight_path_projector
    from mppi.mppi_controller import MPPIController

    def toy_dynamics(state, u_cmd, dt):
        s_next = state.copy()
        s_next[3] += u_cmd[0] * dt
        s_next[4] += u_cmd[1] * dt
        s_next[0] += s_next[3] * np.cos(s_next[2]) * dt
        s_next[1] += s_next[3] * np.sin(s_next[2]) * dt
        s_next[2] += s_next[4] * dt
        return s_next

    ctrl = MPPIController(
        lambda_temperature=1.0,
        Sigma=np.array([0.1, 0.5]),
        K=100,
        H=20,
        dynamics_fn=toy_dynamics,
        dt=0.05,  # H·dt = 1 s preview; see docstring note.
        cost_fn=FrenetQuadraticCost(w_e=10.0, w_psi=1.0, w_u=0.1, u_target=1.5),
    )
    path_proj = straight_path_projector(length=60.0)

    # Initial 5 cm cross-track offset.
    state = np.array([0.0, 0.05, 0.0, 1.5, 0.0])
    dt_sim = 0.01
    n_steps = int(5.0 / dt_sim)  # 500 control steps

    e_perp_hist = []
    for _ in range(n_steps):
        u_apply = ctrl(state, path_proj, rng=rng)
        # Apply the same toy dynamics for the outer loop (perfect internal
        # model: controller's `dynamics_fn` == outer integrator).
        state = toy_dynamics(state, u_apply, dt_sim)
        # Cross-track error is path-relative y (straight path along +x).
        e_perp_hist.append(state[1])

    e_perp_hist = np.array(e_perp_hist)
    # Mask: keep only steady-state region (t > 1 s == k > 100).
    t_idx_steady = int(1.0 / dt_sim)
    e_perp_steady = e_perp_hist[t_idx_steady:]
    assert np.all(np.isfinite(e_perp_steady)), (
        f"NaN/Inf in steady-state e_⊥ trajectory: "
        f"non-finite count = {(~np.isfinite(e_perp_steady)).sum()}"
    )

    e_perp_max = float(np.max(np.abs(e_perp_steady)))
    assert e_perp_max < 0.1, (
        f"max|e_⊥(t > 1 s)| = {e_perp_max:.4f} m >= 0.1 m; "
        f"tracking-error bound ε_track (accompanying paper, Sec. 3.5; "
        f"model-=-truth) warm-start tracking failed."
    )
