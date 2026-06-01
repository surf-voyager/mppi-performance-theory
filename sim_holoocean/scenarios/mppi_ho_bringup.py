"""Locked reduced-order MPPI driving the HoloOcean Fossen torpedo.

Implements the single-simulation contract and the MPPI free-energy estimator +
Frenet quadratic cost (accompanying paper, Sec. 2.2) on the full-order HoloOcean
plant (truth = Fossen full-order torpedo), the sim-to-real validation layer of
Sec. 5 (figure `fig_HO_sim_to_real`).

This is the only module in `sim_holoocean/` that imports `holoocean`. It closes
the sim-to-real loop: the locked reduced-order MPPI anchor
(`sim_python/configs/nominal_anchor.yaml`) runs closed-loop, headless, driving
HoloOcean's Fossen full-order REMUS-100 torpedo (the truth plant) along a benign
low-κ S-curve. The sim-to-real `sup|e_⊥|` and the MPPI per-step latency
(`mppi_latency_ms`) are recorded.

Module dependencies
-------------------
The MPPI controller and its internal rollout model + Frenet geometry are
imported so the controller is identical to the reduced-order (Python)
simulation (the controlled sim-to-real comparison varies only the plant):

    from mppi.mppi_controller import MPPIController            # plant-agnostic
    from mppi.cost import FrenetQuadraticCost
    from sim_python.models.auv_3d_decoupled import step_horizontal_vec  # MPPI internal model
    from sim_python.models.frenet import FrenetFrame           # Frenet projector
    from sim_python.models.phi_auv import PhiAUV               # Φ_AUV scalars (R_min/T_r/...)

The reduced-order benign-tracking scenario provides the structural pattern
(MPPI wiring, S-curve build, warm-up loop) but is not imported.

The full-order plant is HoloOcean Fossen — never the reduced model. The MPPI
internal model stays the reduced-order Nomoto plant; the reduced↔Fossen gap is
the *measurement*, not a discrepancy to align away.

References
----------
- Fossen torpedo scenario (truth plant config): the published torpedo-AUV
  baseline study (validated REMUS-100 baseline, CL_delta=3.0,
  deltaMax_fin_deg=15, r_bg=[0,0,0], r_bb=[0,0,-0.04], GM=0.04 m).
- Fossen closed-loop inner loop pattern from the same baseline study
  (`FossenInterface.update → env.act → env.tick`, NWU↔NED conversion).
- MPPI anchor: `sim_python/configs/nominal_anchor.yaml`.
- HoloOcean 2.3 API:
  `holoocean.make(scenario_cfg=…, show_viewport=…, ticks_per_sec=…, frames_per_sec=…)`,
  `env.tick()`/`env.act(name, action)`/`env.reset()`,
  `state["DynamicsSensor"]` + `state["t"]`, `FossenInterface([name], scenario)` +
  `.set_u_control(name, u)` + `.update(name, state)`, `convert_NWU_to_NED`,
  torpedo control vector
  `[starSternFin, bottomRudderFin, portSternFin, topRudderFin, prop]`,
  nMax=1525.

This module runs headless with HoloOcean + GPU. A pure-arithmetic `__main__`
self-test (no holoocean import) exercises the control map + path arithmetic only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# --- Shared controller + internal model + geometry (imported; not re-implemented) ---
# These are identical to the reduced-order (Python) simulation so the MPPI is
# identical — only the plant (HoloOcean Fossen) differs. mppi/* is the
# plant-agnostic package; sim_python.models is the controller-internal-model +
# geometry.
from mppi.mppi_controller import MPPIController
from mppi.cost import FrenetQuadraticCost
from sim_python.models.auv_3d_decoupled import AUVConfig, step_horizontal_vec
from sim_python.models.frenet import FrenetFrame

# PhiAUV is the shared reduced-order params module (R_min/T_r/s95/θ_ss tables).
# It transitively imports scipy.interpolate. We guard the import so the
# pure-arithmetic __main__ self-test (control map + ε-smooth path geometry —
# neither needs scipy) still runs without scipy installed; where scipy is
# present PhiAUV imports normally and is used by simulate_mppi_ho.
try:
    from sim_python.models.phi_auv import PhiAUV

    _PHI_AUV_AVAILABLE = True
except Exception:  # pragma: no cover - scipy may be absent
    PhiAUV = None  # type: ignore[assignment, misc]
    _PHI_AUV_AVAILABLE = False

# HoloOcean may be absent (it requires the engine + GPU); the pure-arithmetic
# __main__ does not need it. Guard the import so the module stays importable.
try:  # pragma: no cover - import guard (holoocean may be absent)
    import holoocean  # noqa: F401
    from holoocean.fossen_dynamics import FossenInterface
    from holoocean.fossen_dynamics.helper_functions import convert_NWU_to_NED

    _HOLOOCEAN_AVAILABLE = True
except Exception:  # pragma: no cover
    holoocean = None  # type: ignore[assignment]
    FossenInterface = None  # type: ignore[assignment]
    convert_NWU_to_NED = None  # type: ignore[assignment]
    _HOLOOCEAN_AVAILABLE = False


# ---------------------------------------------------------------------------
# Trajectory column contract (mirror sim_holoocean.mc.schema.TRAJ_COLUMNS).
# Kept as a module-local literal so the scenario never imports the dispatcher
# layer; the dispatcher validates the returned frame against schema.TRAJ_COLUMNS.
# ---------------------------------------------------------------------------
TRAJ_COLUMNS: List[str] = [
    "t", "x", "y", "psi", "u", "r", "u_cmd", "r_cmd",
    "e_perp", "e_psi", "s", "mppi_cost_mean", "mppi_cost_std", "mppi_latency_ms",
]


# ===========================================================================
# (a) Fossen torpedo env builder — REMUS-100 baseline config.
# ===========================================================================

#: Validated Fossen REMUS-100 torpedo baseline (truth plant), from the published
#: torpedo-AUV baseline study:
#:   BASELINE_DYNAMICS = {"r_bg": [0,0,0.0], "r_bb": [0,0,-0.04]}   (GM = 0.04 m)
#:   BASELINE_ACTUATOR = {"CL_delta": 3.0, "deltaMax_fin_deg": 15}
#:   DEFAULT_SENSORS   = [{"sensor_type": "DynamicsSensor",
#:                         "configuration": {"UseCOM": True, "UseRPY": False}}]
#: world/package/agent identifiers:
#:   WORLD_DEFAULT="OpenWater", PACKAGE="Ocean", AGENT_TYPE="TorpedoAUV",
#:   AGENT_NAME="auv0", control_scheme=1, fossen_model="torpedo",
#:   control_mode="manualControl", spawn loc=[0,0,-10], rot=[0,0,0].
_BASELINE_DYNAMICS: Dict[str, List[float]] = {
    "r_bg": [0.0, 0.0, 0.00],   # CG at geometric centre → MRB no off-diagonal
    "r_bb": [0.0, 0.0, -0.04],  # CB raised 4 cm → GM = 0.04 m (passive depth hold)
}
_BASELINE_ACTUATOR: Dict[str, float] = {
    "CL_delta": 3.0,            # 6× Fossen default (0.5) — baseline study
    "deltaMax_fin_deg": 15,     # all fins ±15° (Fossen default fin cap)
}
_DEFAULT_SENSORS: List[Dict[str, Any]] = [
    {"sensor_type": "DynamicsSensor",
     "configuration": {"UseCOM": True, "UseRPY": False}},
]

#: Fin mechanical cap (rad) = deltaMax_fin_deg → 15° (baseline study).
FIN_MAX_RAD: float = float(np.deg2rad(15.0))
#: Torpedo thruster rpm ceiling (HoloOcean torpedo model, nMax=1525). The
#: nominal_anchor.yaml uses rpm_max ≈ 1500; we clip at the physical nMax.
RPM_MAX: float = 1525.0

#: Default world / package (the installed Ocean package provides OpenWater).
WORLD_DEFAULT: str = "OpenWater"
PACKAGE_DEFAULT: str = "Ocean"
AGENT_TYPE: str = "TorpedoAUV"
AGENT_NAME: str = "auv0"


@dataclass(frozen=True)
class FossenTorpedoConfig:
    """HoloOcean Fossen torpedo agent config (truth plant).

    From the published torpedo-AUV baseline study (BASELINE_DYNAMICS /
    BASELINE_ACTUATOR / DEFAULT_SENSORS) plus the world/package/agent
    identifiers. This is the validated REMUS-100 baseline.
    """

    world: str = WORLD_DEFAULT
    package_name: str = PACKAGE_DEFAULT
    agent_type: str = AGENT_TYPE
    agent_name: str = AGENT_NAME
    control_scheme: int = 1
    fossen_model: str = "torpedo"
    control_mode: str = "manualControl"
    ticks_per_sec: int = 100
    spawn_depth: float = 10.0  # m, spawn z = -spawn_depth (NWU loc[2] = -10)
    cl_delta: float = 3.0
    delta_max_fin_deg: float = 15.0
    r_bg: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    r_bb: Tuple[float, float, float] = (0.0, 0.0, -0.04)


def build_torpedo_scenario(
    world: str = WORLD_DEFAULT,
    package_name: str = PACKAGE_DEFAULT,
    ticks_per_sec: int = 100,
    spawn_depth: float = 10.0,
) -> Dict[str, Any]:
    """Return the Fossen torpedo HoloOcean scenario dict (truth plant).

    Built from the validated baseline in the published torpedo-AUV baseline
    study. The agent uses `control_scheme=1`, `fossen_model="torpedo"`,
    `control_mode="manualControl"` (so `FossenInterface.set_u_control` is the
    live command channel) and the REMUS-100 baseline dynamics (GM=0.04 m for
    passive depth hold) + actuator (CL_delta=3.0, fin cap ±15°) + a single
    COM/non-RPY DynamicsSensor (required by `FossenInterface`; the sensor name
    defaults to "DynamicsSensor", which the HoloOcean scenario-configuration
    guard accepts).

    Parameters
    ----------
    world : str
        World name in the installed Ocean package (default "OpenWater"). If
        `make()` rejects this, the package's `installed_packages()` world keys
        are the fallback.
    package_name : str
        HoloOcean package providing the world (default "Ocean").
    ticks_per_sec : int
        Fossen integration / engine tick rate (default 100 Hz — matches the
        transient baseline; this benign-tracking step is steady, where 100 Hz is
        adequate. The ≥300 Hz tick-convergence requirement applies to the
        pitch-transient probe).
    spawn_depth : float
        Spawn depth (m); NWU spawn location z = -spawn_depth (10 m down).

    Returns
    -------
    scenario : dict
        Scenario dict consumable by `holoocean.make(scenario_cfg=…)`.
    """
    loc = [0.0, 0.0, -float(spawn_depth)]  # NWU: -z is downward (10 m depth)
    rot = [0.0, 0.0, 0.0]
    agent = {
        "agent_name": AGENT_NAME,
        "agent_type": AGENT_TYPE,
        "control_scheme": 1,
        "fossen_model": "torpedo",
        "control_mode": "manualControl",
        "sensors": [dict(s) for s in _DEFAULT_SENSORS],
        "actuator": dict(_BASELINE_ACTUATOR),
        "dynamics": dict(_BASELINE_DYNAMICS),
        "location": list(loc),
        "rotation": list(rot),
    }
    return {
        "name": "HA_mppi_ho_bringup",
        "world": world,
        "package_name": package_name,
        "main_agent": AGENT_NAME,
        "ticks_per_sec": int(ticks_per_sec),
        "agents": [agent],
    }


# ===========================================================================
# (d) Benign low-κ path + Frenet projector (well inside the C1 wall).
# ===========================================================================
#
# Pattern from the reduced-order benign-tracking scenario. The geometry is a
# 20 m straight lead-in + a 10 m single-sine-cycle S-curve (net-zero heading,
# ε-smooth join: κ→0 at both ends). The Frenet projector is the shared
# `FrenetFrame` (imported — identical to the reduced-order geometry).
#
# Curvature ceiling κ_S: conservative choice
#     κ_S = 0.1 · κ_max(u_lo),  u_lo = 1.0 m/s
# (~90% C1 margin → zero C1 risk on the sim-to-real round-trip). Theory:
# C1 wall κ_max(u) = 1/R_min(u) (accompanying paper, Sec. 3.1) + ε-smooth join
# (accompanying paper, Sec. 3.2).

_STRAIGHT_LEN: float = 20.0   # m, straight lead-in
_SCURVE_LEN: float = 10.0     # m, S-curve segment
_TOTAL_LEN: float = _STRAIGHT_LEN + _SCURVE_LEN  # 30 m total
_S_TABLE_N: int = 4001        # 2.5 mm lookup resolution (≪ 7.5 cm per rollout_dt)

#: Conservative curvature-ceiling factor (κ_S = κ_S_FACTOR · κ_max(u_lo)).
KAPPA_S_FACTOR: float = 0.1   # 0.1× → ~90% C1 margin.
U_LO_FOR_KAPPA: float = 1.0   # m/s, low-speed anchor for κ_max(u_lo) sizing.


def _build_scurve_lookup(
    kappa_S: float,
    s_start: float,
    s_end: float,
    n: int = _S_TABLE_N,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate κ(s) = κ_S·sin(2π·(s−s_start)/L_S) into an (x, y, ψ) lookup.

    A single sine cycle nets zero heading change over the segment (start/end
    tangents both equal the straight-segment tangent ψ=0), and κ→0 at both ends
    (ε-smooth join, accompanying paper, Sec. 3.2 — no instantaneous yaw-rate
    demand at the stitch).
    """
    s_grid = np.linspace(s_start, s_end, n)
    ds = (s_end - s_start) / (n - 1)
    L_S = s_end - s_start
    kappa = kappa_S * np.sin(2.0 * np.pi * (s_grid - s_start) / L_S)
    psi = np.empty(n, dtype=np.float64)
    psi[0] = 0.0
    psi[1:] = np.cumsum(0.5 * (kappa[1:] + kappa[:-1]) * ds)
    cos_psi = np.cos(psi)
    sin_psi = np.sin(psi)
    x = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    x[0] = s_start
    y[0] = 0.0
    x[1:] = s_start + np.cumsum(0.5 * (cos_psi[1:] + cos_psi[:-1]) * ds)
    y[1:] = np.cumsum(0.5 * (sin_psi[1:] + sin_psi[:-1]) * ds)
    return s_grid, x, y, psi


def make_benign_path(
    kappa_S: float,
) -> Callable[[float], Tuple[float, float, float, float]]:
    """Build `path(s) → (x, y, ψ_tangent, κ(s))` for the 30 m benign path.

    The path lives in the HoloOcean NED x-y plane at fixed spawn depth
    (z=−10 m); it is purely horizontal, so the closed-loop driver commands stern
    planes 0.

    Theory cites: κ_max(u) ceiling sizing the S-curve (accompanying paper,
    Sec. 3.1), ε-smooth join (accompanying paper, Sec. 3.2).
    """
    s_grid, x_grid, y_grid, psi_grid = _build_scurve_lookup(
        kappa_S, s_start=_STRAIGHT_LEN, s_end=_TOTAL_LEN
    )

    def path(s: float) -> Tuple[float, float, float, float]:
        if s <= _STRAIGHT_LEN:
            return float(s), 0.0, 0.0, 0.0
        if s >= _TOTAL_LEN:
            x_end = float(x_grid[-1])
            y_end = float(y_grid[-1])
            psi_end = float(psi_grid[-1])
            extra = s - _TOTAL_LEN
            return (
                x_end + extra * float(np.cos(psi_end)),
                y_end + extra * float(np.sin(psi_end)),
                psi_end,
                0.0,
            )
        idx_f = (s - _STRAIGHT_LEN) / _SCURVE_LEN * (_S_TABLE_N - 1)
        i0 = int(np.floor(idx_f))
        i1 = min(i0 + 1, _S_TABLE_N - 1)
        frac = float(idx_f - i0)
        x_s = float((1.0 - frac) * x_grid[i0] + frac * x_grid[i1])
        y_s = float((1.0 - frac) * y_grid[i0] + frac * y_grid[i1])
        psi_s = float((1.0 - frac) * psi_grid[i0] + frac * psi_grid[i1])
        kappa_s = float(
            kappa_S * np.sin(2.0 * np.pi * (s - _STRAIGHT_LEN) / _SCURVE_LEN)
        )
        return x_s, y_s, psi_s, kappa_s

    return path


def make_projector(
    frenet: FrenetFrame,
) -> Callable[[np.ndarray], Tuple[float, float, float]]:
    """Return a stateless MPPI-cost projector closure over the shared `FrenetFrame`.

    Wraps the shared `FrenetFrame.project` (imported — the same Newton
    projection + `FrenetSingularity` guard `(1−κ·e_⊥)<0.01`) so the MPPI cost
    receives `(s, e_⊥, e_ψ)` for a rolled-out world state `(x, y, ψ, …)`.
    """

    def project(state: np.ndarray) -> Tuple[float, float, float]:
        x = float(state[0])
        y = float(state[1])
        psi = float(state[2]) if state.shape[0] > 2 else 0.0
        s, e_perp, e_psi = frenet.project((x, y, psi))
        return float(s), float(e_perp), float(e_psi)

    return project


# ===========================================================================
# (D1) Control mapping (u_cmd, r_cmd) → torpedo actuators.
# ===========================================================================
#
# The MPPI outputs reduced-model commands: u_cmd (surge-speed setpoint, m/s) and
# r_cmd (yaw-rate setpoint, rad/s). The HoloOcean torpedo takes a length-5
# control vector indexed:
#     [0]=starSternFin, [1]=bottomRudder, [2]=portSternFin, [3]=topRudder, [4]=rpm
#
# Interface map (static open-loop):
#   RPM:    rpm = clip(K_RPM · u_cmd, 0, RPM_MAX)
#           K_RPM = 600 rpm·s/m  ⇒  u_target=1.5 m/s → 900 rpm, which matches the
#           straight-run fit v_ss = 0.001006·RPM^1.074 (RPM≈901 @ 1.5 m/s) and the
#           baseline cruise band. RPM_MAX = 1525 (torpedo nMax).
#   RUDDER: anti-symmetric pure-yaw (horizontal benign path):
#           δ = clip(K_P_YAW · r_cmd, ±FIN_MAX_RAD),  FIN_MAX_RAD = 15° = 0.2618 rad
#           bottomRudder(idx1) = +δ, topRudder(idx3) = −δ   (yaw-left convention)
#           stern planes (idx0, idx2) = 0  (no depth change — benign path is flat)
#           K_P_YAW = 2.0 rad-fin per rad/s-yaw-rate (interface gain).
#
# Why proportional/inverse and not model-matching: the interface (command
# mapping) is what realises tracking, not an alignment of the MPPI model to
# Fossen. The reduced↔Fossen gap is the measurement; the map only needs to make
# the closed loop track a benign path.

K_RPM: float = 600.0      # rpm per (m/s); u_target=1.5 → 900 rpm (cruise)
K_P_YAW: float = 2.0      # rad-fin per (rad/s) yaw-rate (interface gain)


def map_cmd_to_torpedo(
    u_cmd: float,
    r_cmd: float,
    *,
    k_rpm: float = K_RPM,
    k_p_yaw: float = K_P_YAW,
    rpm_max: float = RPM_MAX,
    fin_max_rad: float = FIN_MAX_RAD,
) -> np.ndarray:
    """Map reduced (u_cmd, r_cmd) → torpedo `[δ_sStern, δ_botRud, δ_pStern, δ_topRud, rpm]`.

    Static open-loop interface map. See module section (D1) for the derivation
    of K_RPM / K_P_YAW. Anti-symmetric rudders realise a pure yaw moment
    (yaw-left sign); stern planes are held at 0 (benign path is horizontal — no
    commanded depth change).

    Parameters
    ----------
    u_cmd : float
        MPPI surge-speed setpoint (m/s).
    r_cmd : float
        MPPI yaw-rate setpoint (rad/s). Positive = yaw-left (NED yaw rate).
    k_rpm, k_p_yaw, rpm_max, fin_max_rad : float
        Interface gains + saturations (defaults = module constants).

    Returns
    -------
    u_torpedo : np.ndarray, shape (5,)
        `[starSternFin, bottomRudder, portSternFin, topRudder, rpm]`
        (rad, rad, rad, rad, rpm).
    """
    rpm = float(np.clip(k_rpm * u_cmd, 0.0, rpm_max))
    delta = float(np.clip(k_p_yaw * r_cmd, -fin_max_rad, fin_max_rad))
    # idx: [0]=starStern, [1]=botRud(−δ), [2]=portStern, [3]=topRud(+δ), [4]=rpm
    # The rudder yaw sense must match the NED yaw-rate (nu[5]) convention the
    # reduced state feeds MPPI: botRud = −δ, topRud = +δ gives negative feedback
    # (stabilizing). The opposite sign would give positive feedback and a
    # divergent loop. The MPPI + Frenet + reduced-model chain is the validated
    # shared code, so this control-map sign is the only plant-specific choice.
    return np.array([0.0, -delta, 0.0, +delta, rpm], dtype=np.float64)


# ===========================================================================
# (b) MPPI wiring (anchor from nominal_anchor.yaml; warm-start nominal control).
# ===========================================================================


@dataclass(frozen=True)
class AnchorSpec:
    """Locked MPPI anchor, parsed from a flat row_cfg (nominal_anchor.yaml values).

    Default values from `sim_python/configs/nominal_anchor.yaml`:
    λ=0.3, Σ_diag=[0.025, 0.025], K=50, H=20, rollout_dt=0.05,
    cost_w={e_perp:10.0, e_psi:1.0, u_drift:0.1, w_r:0.5}.
    """

    lam: float = 0.3
    Sigma_diag: Tuple[float, float] = (0.025, 0.025)
    K: int = 50
    H: int = 20
    rollout_dt: float = 0.05
    w_e: float = 10.0
    w_psi: float = 1.0
    w_u: float = 0.1
    w_r: float = 0.5
    u_target: float = 1.5


def _anchor_from_row(row_cfg: Dict[str, Any]) -> AnchorSpec:
    """Build an `AnchorSpec` from a flat dispatcher row_cfg dict.

    Reads the anchor keys the dispatcher inlines from the YAML anchor block:
    `lambda`, `Sigma_diag` (or `Sigma_u`/`Sigma_r`), `K`, `H`, `rollout_dt`,
    `cost_w.{e_perp,e_psi,u_drift,w_r}`, `u_target`. Defaults fall back to the
    nominal_anchor.yaml values when a key is absent.
    """
    sigma = row_cfg.get("Sigma_diag")
    if sigma is not None:
        sigma_t = (float(sigma[0]), float(sigma[1]))
    else:
        sigma_t = (
            float(row_cfg.get("Sigma_u", 0.025)),
            float(row_cfg.get("Sigma_r", 0.025)),
        )
    cost_w = row_cfg.get("cost_w", {}) or {}
    return AnchorSpec(
        lam=float(row_cfg.get("lambda", 0.3)),
        Sigma_diag=sigma_t,
        K=int(row_cfg.get("K", 50)),
        H=int(row_cfg.get("H", 20)),
        rollout_dt=float(row_cfg.get("rollout_dt", 0.05)),
        w_e=float(cost_w.get("e_perp", 10.0)),
        w_psi=float(cost_w.get("e_psi", 1.0)),
        w_u=float(cost_w.get("u_drift", 0.1)),
        w_r=float(cost_w.get("w_r", 0.5)),
        u_target=float(row_cfg.get("u_target", 1.5)),
    )


def _build_controller(
    anchor: AnchorSpec,
    phi_auv: PhiAUV,
    auv_cfg: AUVConfig,
    projector: Callable[[np.ndarray], Tuple[float, float, float]],
) -> MPPIController:
    """Wire the shared MPPIController over the shared reduced-order internal model.

    The MPPI internal rollout model is the reduced-order Nomoto plant
    `step_horizontal_vec` (imported, identical), with the speed-aware r-cap
    threaded via `phi_auv_for_r_cap=phi_auv` (C1 wall, accompanying paper,
    Sec. 3.1). The cost is the shared `FrenetQuadraticCost` with the anchor cost
    weights (incl. w_r). Warm-start nominal = tile([u_target, 0], (H,1)) to
    prevent the first-tick surge collapse (benign-tracking pattern).

    Theory cite: MPPI free-energy + Frenet cost (accompanying paper, Sec. 2.2);
    nominal_anchor.yaml.
    """
    cost_fn = FrenetQuadraticCost(
        w_e=anchor.w_e, w_psi=anchor.w_psi, w_u=anchor.w_u,
        w_r=anchor.w_r, u_target=anchor.u_target,
    )

    def dynamics_fn_vec(
        state_K: np.ndarray, u_K: np.ndarray, dt_: float
    ) -> np.ndarray:
        """K-batched MPPI internal plant: state_K (K,5), u_K (K,2)=(u_cmd, r_cmd).

        Single numpy broadcast (`step_horizontal_vec`) advances all K rollouts
        one rollout_dt. Speed-aware r-cap honoured via phi_auv_for_r_cap.
        This is the reduced-order internal model — not the Fossen plant.
        """
        return step_horizontal_vec(
            state_K, u_K[:, 0], u_K[:, 1], auv_cfg, dt_,
            phi_auv_for_r_cap=phi_auv,
        )

    controller = MPPIController(
        lambda_temperature=anchor.lam,
        Sigma=np.asarray(anchor.Sigma_diag, dtype=np.float64),
        K=anchor.K,
        H=anchor.H,
        dynamics_fn=dynamics_fn_vec,
        dt=anchor.rollout_dt,
        cost_fn=cost_fn,
        vectorized_rollout=True,
    )
    # One-shot warm-start anchor at [u_target, 0]: without it the zero warm-start
    # drives u_cmd ≈ 0 for the first ~1 s, collapsing surge (benign-tracking
    # pattern).
    controller._u_nominal = np.tile(
        np.array([anchor.u_target, 0.0], dtype=np.float64), (anchor.H, 1)
    )
    return controller


# ===========================================================================
# (c) Closed-loop driver — Fossen inner loop + timed MPPI.
# ===========================================================================


def _empty_traj() -> Dict[str, List[float]]:
    """Allocate an empty per-column trajectory accumulator (TRAJ_COLUMNS order)."""
    return {c: [] for c in TRAJ_COLUMNS}


def simulate_mppi_ho(
    scenario_cfg: Dict[str, Any],
    anchor: AnchorSpec,
    path_id: str,
    seed: int,
    *,
    t_end: float,
    ticks_per_sec: int,
    dt_ctrl: float,
    phi_auv: Optional[PhiAUV] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Run one closed-loop MPPI + Fossen-torpedo episode on the benign path.

    The locked reduced-order MPPI (internal model + Frenet geometry, shared with
    the reduced-order simulation) runs at `1/dt_ctrl` Hz; the HoloOcean Fossen
    torpedo (truth plant) integrates at `ticks_per_sec` Hz. Each control tick
    holds the mapped torpedo command over `n_sub = round(dt_ctrl · ticks_per_sec)`
    Fossen sub-ticks (the inner loop: `FossenInterface.update → env.act →
    env.tick`).

    Determinism: `rng = np.random.Generator(np.random.PCG64(seed))`.

    Parameters
    ----------
    scenario_cfg : dict
        Fossen torpedo scenario from `build_torpedo_scenario`.
    anchor : AnchorSpec
        Locked MPPI anchor.
    path_id : str
        Benign path identifier (e.g. "benign_S").
    seed : int
        Deterministic seed.
    t_end : float
        Episode duration (s).
    ticks_per_sec : int
        Fossen integration rate (Hz).
    dt_ctrl : float
        MPPI control period (s) = anchor.rollout_dt.
    phi_auv : PhiAUV, optional
        Φ_AUV scalars (default: a fresh `PhiAUV()`). Used for the reduced-model
        AUVConfig tables + the κ_S(u_lo) S-curve sizing.

    Returns
    -------
    (traj_df, summary_dict) : tuple
        `traj_df` is a pandas DataFrame with columns == TRAJ_COLUMNS (no engine).
        `summary_dict` carries the interface-contract keys (sup_e_perp,
        collision_flag, lost_flag, coverage_count, delta_onset_emp, Delta_3,
        status, path_id, seed, latency_p50, latency_p90, latency_mean).

    Theory cite: MPPI free-energy + Frenet cost (accompanying paper, Sec. 2.2);
    Fossen plant config from the baseline study; nominal_anchor.yaml.
    """
    if not _HOLOOCEAN_AVAILABLE:  # pragma: no cover - requires the engine
        raise RuntimeError(
            "holoocean unavailable — simulate_mppi_ho requires a working "
            "HoloOcean install + GPU (run via sim_holoocean.mc.dispatcher)."
        )
    import pandas as pd  # local import: pandas is only needed on the run path

    if phi_auv is None:
        if not _PHI_AUV_AVAILABLE:  # pragma: no cover - scipy present on the run path
            raise RuntimeError(
                "PhiAUV unavailable (scipy missing) — the run path was reached "
                "without a Φ_AUV instance."
            )
        phi_auv = PhiAUV()

    # ---- Reduced-model internal config (shared reduced-order plant tables) ----
    auv_cfg = AUVConfig(
        u_max=2.5,
        R_min_table=phi_auv.R_min,
        T_r_table=phi_auv.T_r,
        s95_table=phi_auv.s95,
        theta_ss_table=phi_auv.theta_ss,
    )

    # ---- Benign path + shared Frenet projector (well inside C1) ---------------
    kappa_max_lo = float(phi_auv.kappa_max(U_LO_FOR_KAPPA))
    kappa_S = KAPPA_S_FACTOR * kappa_max_lo  # κ_S = 0.1 · κ_max(u_lo)
    path_callable = make_benign_path(kappa_S=kappa_S)
    frenet_diag = FrenetFrame(path_callable=path_callable, length=_TOTAL_LEN)
    frenet_cost = FrenetFrame(path_callable=path_callable, length=_TOTAL_LEN)
    projector = make_projector(frenet_cost)

    # ---- MPPI controller (shared, identical to the reduced-order run) --------
    controller = _build_controller(anchor, phi_auv, auv_cfg, projector)
    rng = np.random.Generator(np.random.PCG64(int(seed)))

    # ---- HoloOcean env + Fossen interface ------------------------------------
    traj = _empty_traj()
    status = "ok"
    n_ctrl = int(round(t_end / dt_ctrl))
    n_sub = max(1, int(round(dt_ctrl * ticks_per_sec)))

    # frames_per_sec=False ⇒ uncapped headless (fastest).
    with holoocean.make(
        scenario_cfg=scenario_cfg,
        show_viewport=False,
        ticks_per_sec=int(ticks_per_sec),
        frames_per_sec=False,
    ) as env:
        env.reset()
        fossen = FossenInterface([AGENT_NAME], scenario_cfg)
        # Prime: set a benign initial command and take one tick to populate state.
        fossen.set_u_control(AGENT_NAME, map_cmd_to_torpedo(anchor.u_target, 0.0))
        state = env.tick()

        # --- Warm-up MPPI tick (dropped from latency stats). ------------------
        dyn = state.get("DynamicsSensor")
        if dyn is None or not np.all(np.isfinite(dyn)):
            status = "nan_state"
        else:
            eta, nu = convert_NWU_to_NED(dyn)
            z = np.array([eta[0], eta[1], eta[5], nu[0], nu[5]], dtype=np.float64)
            try:
                _ = controller(z, projector, rng=rng)
            except FrenetFrame.FrenetSingularity:
                status = "singular"
            except Exception as exc:  # pragma: no cover
                status = f"warmup_fail:{exc!r}"

        # --- Control loop -----------------------------------------------------
        for kctrl in range(n_ctrl):
            if status != "ok":
                break
            dyn = state.get("DynamicsSensor")
            if dyn is None or not np.all(np.isfinite(dyn)):
                status = "nan_state"
                break
            eta, nu = convert_NWU_to_NED(dyn)
            # Reduced state estimate from the truth plant:
            #   x=eta[0], y=eta[1], ψ=eta[5], u=nu[0] (body surge), r=nu[5].
            z = np.array([eta[0], eta[1], eta[5], nu[0], nu[5]], dtype=np.float64)
            t_now = float(state.get("t", kctrl * dt_ctrl))

            # Frenet projection on the CURRENT state (logged diagnostics).
            try:
                s_log, e_perp, e_psi = frenet_diag.project(
                    (float(z[0]), float(z[1]), float(z[2]))
                )
            except FrenetFrame.FrenetSingularity:
                status = "singular"
                break

            # Timed MPPI solve (latency datapoint).
            try:
                t0 = time.perf_counter()
                u_apply = controller(z, projector, rng=rng)
                lat_ms = (time.perf_counter() - t0) * 1e3
            except FrenetFrame.FrenetSingularity:
                status = "singular"
                break
            except Exception as exc:  # pragma: no cover
                status = f"mppi_fail:{exc!r}"
                break
            u_cmd = float(u_apply[0])
            r_cmd = float(u_apply[1])

            lc = controller.last_costs
            if lc is not None and np.isfinite(lc).all():
                cost_mean = float(np.mean(lc))
                cost_std = float(np.std(lc))
            else:
                cost_mean = float("nan")
                cost_std = float("nan")

            # Log the per-step row (TRAJ_COLUMNS order).
            traj["t"].append(t_now)
            traj["x"].append(float(z[0]))
            traj["y"].append(float(z[1]))
            traj["psi"].append(float(z[2]))
            traj["u"].append(float(z[3]))
            traj["r"].append(float(z[4]))
            traj["u_cmd"].append(u_cmd)
            traj["r_cmd"].append(r_cmd)
            traj["e_perp"].append(float(e_perp))
            traj["e_psi"].append(float(e_psi))
            traj["s"].append(float(s_log))
            traj["mppi_cost_mean"].append(cost_mean)
            traj["mppi_cost_std"].append(cost_std)
            traj["mppi_latency_ms"].append(float(lat_ms))

            # --- Control mapping (D1) → set torpedo command. ------------------
            u_torpedo = map_cmd_to_torpedo(u_cmd, r_cmd)
            fossen.set_u_control(AGENT_NAME, u_torpedo)

            # --- Advance Fossen n_sub ticks holding the command (inner loop). -
            broke = False
            for _ in range(n_sub):
                accel = fossen.update(AGENT_NAME, state)
                if not np.all(np.isfinite(accel)):
                    status = "nan_state"
                    broke = True
                    break
                env.act(AGENT_NAME, accel)
                state = env.tick()
                dyn_s = state.get("DynamicsSensor")
                if dyn_s is None or not np.all(np.isfinite(dyn_s)):
                    status = "nan_state"
                    broke = True
                    break
            if broke:
                break

    # ---- Reduce to summary scalars (INTERFACE CONTRACT keys) -----------------
    traj_df = pd.DataFrame(traj, columns=TRAJ_COLUMNS)
    e_perp_arr = np.asarray(traj["e_perp"], dtype=np.float64)
    lat_arr = np.asarray(traj["mppi_latency_ms"], dtype=np.float64)
    finite_e = e_perp_arr[np.isfinite(e_perp_arr)]
    finite_lat = lat_arr[np.isfinite(lat_arr)]

    sup_e_perp = float(np.max(np.abs(finite_e))) if finite_e.size > 0 else float("nan")
    if finite_lat.size > 0:
        latency_p50 = float(np.quantile(finite_lat, 0.50))
        latency_p90 = float(np.quantile(finite_lat, 0.90))
        latency_mean = float(np.mean(finite_lat))
    else:
        latency_p50 = latency_p90 = latency_mean = float("nan")

    lost_flag = bool(
        (finite_e.size > 0 and np.max(np.abs(finite_e)) > 2.0)
        or (status != "ok")
    )

    summary_dict: Dict[str, Any] = {
        "sup_e_perp": sup_e_perp,
        "collision_flag": False,         # no obstacles on the benign path
        "lost_flag": lost_flag,
        "coverage_count": float("nan"),  # not probed here
        "delta_onset_emp": float("nan"), # not probed here
        "Delta_3": float("nan"),         # not probed here
        "status": status,
        "path_id": str(path_id),
        "seed": int(seed),
        "latency_p50": latency_p50,
        "latency_p90": latency_p90,
        "latency_mean": latency_mean,
    }
    return traj_df, summary_dict


# ===========================================================================
# Dispatcher entry adapter (interface contract).
# ===========================================================================


def simulate_for_dispatcher(row_cfg: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
    """Registry entry: flat `row_cfg` dict → `(traj_df, summary_dict)`.

    Interface contract (the dispatcher calls this): `row_cfg` is a flat dict
    carrying `ticks_per_sec, t_end, dt_ctrl, u_target, world, package_name,
    path_id, seed` plus the anchor keys (`lambda`,
    `Sigma_diag`/`Sigma_u`/`Sigma_r`, `K`, `H`, `rollout_dt`, `cost_w…`). Returns
    `(traj_df, summary_dict)` where `traj_df.columns == TRAJ_COLUMNS` (the
    dispatcher appends `engine`/`config_hash`) and `summary_dict` has the
    contract keys. `coverage_count/delta_onset_emp/Delta_3` stay NaN here.

    Theory cite: single-simulation output contract.
    """
    anchor = _anchor_from_row(row_cfg)
    ticks_per_sec = int(row_cfg.get("ticks_per_sec", 100))
    t_end = float(row_cfg.get("t_end", 30.0))
    dt_ctrl = float(row_cfg.get("dt_ctrl", anchor.rollout_dt))
    world = str(row_cfg.get("world", WORLD_DEFAULT))
    package_name = str(row_cfg.get("package_name", PACKAGE_DEFAULT))
    spawn_depth = float(row_cfg.get("spawn_depth", 10.0))
    path_id = str(row_cfg.get("path_id", "benign_S"))
    seed = int(row_cfg.get("seed", 42))

    scenario_cfg = build_torpedo_scenario(
        world=world,
        package_name=package_name,
        ticks_per_sec=ticks_per_sec,
        spawn_depth=spawn_depth,
    )
    return simulate_mppi_ho(
        scenario_cfg,
        anchor,
        path_id,
        seed,
        t_end=t_end,
        ticks_per_sec=ticks_per_sec,
        dt_ctrl=dt_ctrl,
        phi_auv=PhiAUV() if _PHI_AUV_AVAILABLE else None,
    )


# ===========================================================================
# Pure-arithmetic __main__ self-test (no holoocean / no sim execution).
#
# This block self-tests only the deterministic arithmetic that needs no engine:
# the (D1) control map + the benign-path/κ_S sizing. It imports numpy +
# sim_python.models (no holoocean), so it runs as a regression guard without the
# engine installed. It does not call simulate_mppi_ho.
# ===========================================================================
if __name__ == "__main__":
    print("mppi_ho_bringup self-test (pure arithmetic; no holoocean) ...")

    # --- (D1) control-map arithmetic ----------------------------------------
    # u_target=1.5 → rpm = 600*1.5 = 900 (cruise), r_cmd=0 → all fins 0.
    u_t = 1.5
    u_cruise = map_cmd_to_torpedo(u_t, 0.0)
    assert u_cruise.shape == (5,), f"control vector shape {u_cruise.shape} != (5,)"
    assert abs(u_cruise[4] - 900.0) < 1e-9, f"cruise rpm {u_cruise[4]} != 900"
    assert np.allclose(u_cruise[:4], 0.0), f"fins not zero at r_cmd=0: {u_cruise[:4]}"
    print(f"  cruise map  u_cmd=1.5,r_cmd=0  → rpm={u_cruise[4]:.1f}, fins=0  OK")

    # rpm saturates at RPM_MAX; rudder anti-symmetric + clipped at ±15°.
    u_sat = map_cmd_to_torpedo(10.0, 0.0)  # 600*10 = 6000 >> 1525 → clip
    assert abs(u_sat[4] - RPM_MAX) < 1e-9, f"rpm not clipped to {RPM_MAX}: {u_sat[4]}"
    u_yawL = map_cmd_to_torpedo(1.5, 0.5)  # K_P_YAW*0.5 = 1.0 rad >> 0.2618 → clip
    # Rudder sign: botRud = −δ, topRud = +δ (see map_cmd_to_torpedo).
    assert abs(u_yawL[1] + FIN_MAX_RAD) < 1e-9, f"botRud not −15°: {u_yawL[1]}"
    assert abs(u_yawL[3] - FIN_MAX_RAD) < 1e-9, f"topRud not +15°: {u_yawL[3]}"
    assert abs(u_yawL[1] + u_yawL[3]) < 1e-12, "rudders not anti-symmetric"
    # small r_cmd stays in the linear (unclipped) regime: δ = K_P_YAW·r_cmd.
    r_small = 0.05
    u_lin = map_cmd_to_torpedo(1.5, r_small)
    assert abs(u_lin[1] + K_P_YAW * r_small) < 1e-12, "linear rudder map wrong (botRud=−δ)"
    assert abs(u_lin[3] - K_P_YAW * r_small) < 1e-12, "linear rudder anti-sym wrong (topRud=+δ)"
    print(f"  saturation  rpm→{u_sat[4]:.0f}, rudder→±{np.rad2deg(FIN_MAX_RAD):.0f}°,"
          f" anti-symmetric  OK")
    print(f"  linear map  r_cmd=0.05 → δ_bot=+{np.rad2deg(u_lin[1]):.3f}°"
          f" / δ_top={np.rad2deg(u_lin[3]):.3f}°  OK")

    # --- (d) κ_S sizing — the PhiAUV check is scipy-gated -------------------
    if _PHI_AUV_AVAILABLE:
        phi = PhiAUV()
        kappa_max_lo = float(phi.kappa_max(U_LO_FOR_KAPPA))
        kappa_S = KAPPA_S_FACTOR * kappa_max_lo
        assert kappa_S < kappa_max_lo, "κ_S must be well below κ_max(u_lo)"
        print(f"  κ_S sizing  κ_max(u_lo=1.0)={kappa_max_lo:.5f} 1/m,"
              f" κ_S=0.1×={kappa_S:.5f} 1/m (R_S={1.0/kappa_S:.1f} m, ~90% C1 margin)  OK")
    else:
        # When scipy is absent PhiAUV is unavailable. Use the κ_S that the
        # 0.1·κ_max(u_lo=1.0) sizing yields (κ_max(1.0)=1/R_min(1.0); R_min(1.0)
        # ≈ 7.57 m via the turn-radius fit → κ_max≈0.1321, κ_S≈0.01321) for the
        # geometry checks below. The exact value is asserted in the gated branch.
        kappa_S = 0.1 * (1.0 / 7.573)
        print(f"  κ_S sizing  [scipy absent locally → PhiAUV gated; using test"
              f" κ_S={kappa_S:.5f} 1/m for geometry checks]  SKIP-REMOTE")

    path = make_benign_path(kappa_S=kappa_S)
    # Straight lead-in: κ=0, y=0, ψ=0 at s in [0, 20].
    x0, y0, psi0, k0 = path(5.0)
    assert abs(y0) < 1e-12 and abs(psi0) < 1e-12 and abs(k0) < 1e-12, "straight seg wrong"
    assert abs(x0 - 5.0) < 1e-9, f"straight x mismatch: {x0}"
    # Mid S-curve: κ at quarter-cycle = +κ_S (sin(π/2)); net heading at end ≈ 0.
    _, _, _, k_quarter = path(_STRAIGHT_LEN + 0.25 * _SCURVE_LEN)
    assert abs(k_quarter - kappa_S) < 1e-9, f"κ peak mismatch: {k_quarter} vs {kappa_S}"
    _, _, psi_end, _ = path(_TOTAL_LEN)
    assert abs(psi_end) < 1e-3, f"net heading not ≈0 after full sine cycle: {psi_end}"
    print(f"  benign path  straight κ=0; S-curve κ_peak={k_quarter:.5f};"
          f" net ψ(end)={psi_end:+.2e} rad (≈0)  OK")

    # --- Frenet projector parity vs shared FrenetFrame ----------------------
    frenet = FrenetFrame(path_callable=path, length=_TOTAL_LEN)
    proj = make_projector(frenet)
    # Vehicle 5 cm left of the straight lead-in at x=10 → e_⊥≈0.05, s≈10.
    s_p, e_p, epsi_p = proj(np.array([10.0, 0.05, 0.0]))
    assert abs(s_p - 10.0) < 1e-3 and abs(e_p - 0.05) < 1e-3, \
        f"projector parity: s={s_p}, e_perp={e_p}"
    print(f"  projector   (10, 0.05, 0) → s={s_p:.4f}, e_⊥={e_p:+.4f},"
          f" e_ψ={epsi_p:+.2e}  OK")

    # --- Anchor parse from a flat row_cfg (defaults = nominal_anchor.yaml) ---
    anchor = _anchor_from_row({
        "lambda": 0.3, "Sigma_diag": [0.025, 0.025], "K": 50, "H": 20,
        "rollout_dt": 0.05, "u_target": 1.5,
        "cost_w": {"e_perp": 10.0, "e_psi": 1.0, "u_drift": 0.1, "w_r": 0.5},
    })
    assert anchor.lam == 0.3 and anchor.K == 50 and anchor.H == 20, "anchor parse"
    assert anchor.Sigma_diag == (0.025, 0.025) and anchor.w_r == 0.5, "anchor cost/Σ"
    print(f"  anchor      λ={anchor.lam}, Σ={anchor.Sigma_diag}, K={anchor.K},"
          f" H={anchor.H}, w_r={anchor.w_r}  OK")

    print("mppi_ho_bringup self-test PASS (control map + path + projector + anchor;"
          " no holoocean, no sim).")
