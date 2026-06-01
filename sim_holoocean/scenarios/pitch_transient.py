"""Open-loop pitch-transient dynamics probe (no MPPI).

Measures ``T_pitch`` (the pitch step-response time constant) on the HoloOcean
Fossen full-order torpedo via an open-loop stern-plane pitch step, with a
tick-rate convergence sweep, to anchor the vertical C2 condition (accompanying
paper, Sec. 3.2). This is a plant-characterization probe — there is no MPPI, no
Frenet, no tracking schema here.

Truth plant = Fossen full-order torpedo. Mirrors the published torpedo-AUV
baseline study:
  - PITCH INPUT: anti-symmetric stern planes ``[starStern(idx0)=+δ,
    botRud(idx1)=0, portStern(idx2)=-δ, topRud(idx3)=0, rpm]`` give a pure pitch
    moment (roll cancels). ``+pitch = nose-up = vz_NED < 0``. State readout
    (``eta[4]``=pitch, ``nu[4]``=q, ``vz_ned = -u·sinθ + w·cosθ``).
  - the transient inner loop (``FossenInterface.update → env.act → env.tick``,
    ``convert_NWU_to_NED``, per-rate CSV, ``ticks_per_sec`` sweep) and the
    first-order fit (now in ``sim_holoocean/analysis/pitch_fit.py``).

The Fossen torpedo env is the same truth plant as the bring-up scenario: this
module reuses ``build_torpedo_scenario`` from
``sim_holoocean/scenarios/mppi_ho_bringup.py`` (no fork — identical REMUS-100
baseline: CL_delta=3.0, fin ±15°, r_bg=[0,0,0], r_bb=[0,0,-0.04], GM=0.04 m).

Theory cites
------------
- Vertical C2 (accompanying paper, Sec. 3.2): ``T_pitch`` is the empirical
  pitch/depth channel time constant the closed-loop tracker's vertical demand
  must respect (C2 = the dynamics-feasibility wall; vertical channel).
- Why ≥300 Hz: the Fossen integration step == tick period, so sub-second
  transients need ``dt ≪ T``; 300 Hz already converges to <1% vs 600 Hz.

HoloOcean 2.3 API (the same calls as the bring-up scenario):
  ``holoocean.make(scenario_cfg=…, show_viewport=…, frames_per_sec=…)``;
  ``env.tick()`` / ``env.act(name, action)``; ``state["DynamicsSensor"]``;
  ``FossenInterface([name], scenario)`` + ``.set_u_control(name, u)`` +
  ``.update(name, state)``; ``convert_NWU_to_NED``; torpedo control vector
  ``[starSternFin, bottomRudderFin, portSternFin, topRudderFin, prop]``.

This module requires the HoloOcean engine + GPU. It is the only
holoocean-importing module besides the bring-up scenario (guarded import,
mirroring mppi_ho_bringup.py). There is no sim-executing ``__main__`` — the CLI
``main(argv)`` is the entry point.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# Reuse the bring-up Fossen torpedo env builder (same truth plant — no fork).
from sim_holoocean.scenarios.mppi_ho_bringup import (
    AGENT_NAME,
    PACKAGE_DEFAULT,
    WORLD_DEFAULT,
    build_torpedo_scenario,
)

# HoloOcean may be absent (it requires the engine + GPU). The guarded import
# mirrors mppi_ho_bringup.py so the module stays importable for tooling.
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
# CSV column contract. One CSV per tick rate; columns mirror the turn-transient
# log but specialised to the pitch channel + the open-loop command.
# ---------------------------------------------------------------------------
CSV_COLUMNS: List[str] = [
    "t",
    "x", "y", "z",
    "roll", "pitch_rad", "pitch_deg", "yaw",
    "u", "v", "w",
    "p", "q", "r",
    "vz_ned",
    "stern_cmd_deg", "rpm", "ticks_per_sec",
]

#: Default cruise spawn depth (m); NWU spawn z = -spawn_depth. 50 m leaves
#: ±30 m vertical margin for the pitch excursion (the pitch step climbs/dives
#: over 30 s).
SPAWN_DEPTH_DEFAULT: float = 50.0

#: Fin mechanical cap (deg) — REMUS-100 baseline ``deltaMax_fin_deg`` (the same
#: ±15° cap the bring-up scenario uses; the step δ=10° stays safely inside it).
FIN_DEG_MAX: float = 15.0


@dataclass(frozen=True)
class PitchStepConfig:
    """Open-loop pitch-step probe parameters.

    Trim at cruise ``rpm`` (≈1.5 m/s, the bring-up ``k_rpm`` anchor: 600·1.5 =
    900 rpm), then at t=0 apply an anti-symmetric stern-plane step of ``fin_deg``
    (idx0=+δ, idx2=-δ → pure pitch, roll cancels). Log the transient for
    ``t_end`` seconds at the given ``ticks_per_sec``.
    """

    rpm: float = 900.0
    fin_deg: float = 10.0
    t_end: float = 30.0
    ticks_per_sec: int = 300
    world: str = WORLD_DEFAULT
    package_name: str = PACKAGE_DEFAULT
    spawn_depth: float = SPAWN_DEPTH_DEFAULT
    fit_window: float = 10.0


def _pitch_step_u_control(rpm: float, fin_deg: float) -> "np.ndarray":
    """Build the anti-symmetric stern-plane pitch control vector.

    A pure pitch moment needs the two horizontal stern planes deflected with
    opposite sign (anti-symmetric) so their vertical forces add to a pitch couple
    and the roll components cancel. The length-5 torpedo control vector is
    indexed:

        ``[0]=starSternFin, [1]=bottomRudder, [2]=portSternFin, [3]=topRudder, [4]=rpm``

    so the pitch step is ``[+δ, 0, -δ, 0, rpm]`` (δ in rad). The rudders
    (idx1/idx3) stay 0 — no yaw. ``+δ`` (nose-up) gives ``+pitch`` and
    ``vz_NED < 0`` (rise) per the Fossen convention.

    Parameters
    ----------
    rpm : float
        Cruise thruster rpm (held constant through the transient).
    fin_deg : float
        Signed stern-plane step magnitude in degrees (e.g. +10).

    Returns
    -------
    np.ndarray, shape (5,)
        ``[+fin_rad, 0, -fin_rad, 0, rpm]``.
    """
    fin_rad = float(np.deg2rad(fin_deg))
    return np.array([+fin_rad, 0.0, -fin_rad, 0.0, float(rpm)], dtype=np.float64)


def run_pitch_step(
    rpm: float,
    fin_deg: float,
    t_end: float,
    ticks_per_sec: int,
    *,
    world: str = WORLD_DEFAULT,
    package_name: str = PACKAGE_DEFAULT,
    spawn_depth: float = SPAWN_DEPTH_DEFAULT,
    seed: Optional[int] = None,
) -> Any:
    """Run one open-loop pitch-step transient → pandas DataFrame.

    Trims the Fossen torpedo at cruise ``rpm`` and applies the anti-symmetric
    stern-plane pitch step ``fin_deg`` at t=0 (the command is set once before the
    first tick — open-loop, no MPPI). Logs the transient at ``ticks_per_sec`` for
    ``t_end`` seconds, one row per tick.

    Inner loop: ``accel = fossen.update(name, state)`` →
    ``env.act(name, accel)`` → ``state = env.tick()``; state read back via
    ``eta, nu = convert_NWU_to_NED(state["DynamicsSensor"])`` with
    ``pitch = eta[4]`` (rad), ``q = nu[4]`` (pitch rate), ``w = nu[2]``,
    ``vz_ned = -u·sin(pitch) + w·cos(pitch)``.

    The dynamics are deterministic, so ``seed`` is currently unused (no sampling
    in this open-loop probe); it is accepted + threaded only for call-site
    parity with the determinism convention.

    Parameters
    ----------
    rpm : float
        Cruise thruster rpm (≈900 → 1.5 m/s, the bring-up anchor).
    fin_deg : float
        Signed anti-symmetric stern-plane step (deg). ``|fin_deg|`` must be
        ≤ ``FIN_DEG_MAX`` (±15° fin cap).
    t_end : float
        Transient duration (s).
    ticks_per_sec : int
        Fossen integration / engine tick rate (Hz). The integration step is
        ``1/ticks_per_sec`` — must be ``≪ T_pitch``.
    world, package_name : str
        HoloOcean world + package (defaults = OpenWater / Ocean).
    spawn_depth : float
        Spawn depth (m); NWU spawn z = -spawn_depth.
    seed : int, optional
        Accepted for determinism-convention parity (unused — open-loop).

    Returns
    -------
    pandas.DataFrame
        Columns == ``CSV_COLUMNS``, one row per logged tick.

    Raises
    ------
    RuntimeError
        If holoocean is unavailable, or the run aborts on a non-finite ``accel``
        / missing ``DynamicsSensor``.
    ValueError
        If ``|fin_deg|`` exceeds the ±15° fin cap.
    """
    if not _HOLOOCEAN_AVAILABLE:  # pragma: no cover - requires the engine
        raise RuntimeError(
            "holoocean unavailable — run_pitch_step requires a working "
            "HoloOcean install + GPU (run via "
            "`python -m sim_holoocean.scenarios.pitch_transient`)."
        )
    if abs(fin_deg) > FIN_DEG_MAX + 1e-6:
        raise ValueError(
            f"|fin_deg|={abs(fin_deg)} exceeds FIN_DEG_MAX={FIN_DEG_MAX}° "
            "(REMUS-100 stern-plane cap)."
        )
    import pandas as pd  # local import: pandas is only needed on the run path

    scenario = build_torpedo_scenario(
        world=world,
        package_name=package_name,
        ticks_per_sec=int(ticks_per_sec),
        spawn_depth=spawn_depth,
    )
    u_control = _pitch_step_u_control(rpm, fin_deg)

    rows: List[List[float]] = []
    abort_reason: Optional[str] = None
    tick_idx = 0
    t0_wall = time.perf_counter()

    # frames_per_sec=False ⇒ uncapped headless (fastest; a frame cap is only
    # useful for a human-watchable viewport — headless sweeps want uncapped).
    with holoocean.make(
        scenario_cfg=scenario,
        show_viewport=False,
        frames_per_sec=False,
    ) as env:
        fossen = FossenInterface([AGENT_NAME], scenario)
        # Open-loop pitch step: set the anti-symmetric stern command ONCE at t=0.
        fossen.set_u_control(AGENT_NAME, u_control)
        state = env.tick()

        while True:
            accel = fossen.update(AGENT_NAME, state)
            if not np.all(np.isfinite(accel)):
                abort_reason = f"non-finite accel at tick {tick_idx}"
                break
            env.act(AGENT_NAME, accel)
            state = env.tick()
            tick_idx += 1

            dyn = state.get("DynamicsSensor")
            if dyn is None or not np.all(np.isfinite(dyn)):
                abort_reason = f"DynamicsSensor missing/NaN at tick {tick_idx}"
                break

            eta, nu = convert_NWU_to_NED(dyn)
            t_sim = tick_idx / float(ticks_per_sec)

            # State readout. eta = [x,y,z,roll,pitch,yaw];
            # nu = [u,v,w,p,q,r] (body). +pitch = nose-up (Fossen convention).
            x, y, z = float(eta[0]), float(eta[1]), float(eta[2])
            roll = float(eta[3])
            pitch_rad = float(eta[4])
            yaw = float(eta[5])
            u_b, v_b, w_b = float(nu[0]), float(nu[1]), float(nu[2])
            p_b, q_b, r_b = float(nu[3]), float(nu[4]), float(nu[5])
            vz_ned = -u_b * np.sin(pitch_rad) + w_b * np.cos(pitch_rad)

            rows.append([
                t_sim,
                x, y, z,
                roll, pitch_rad, float(np.rad2deg(pitch_rad)), yaw,
                u_b, v_b, w_b,
                p_b, q_b, r_b,
                float(vz_ned),
                float(fin_deg), float(rpm), int(ticks_per_sec),
            ])

            if t_sim >= t_end:
                abort_reason = "duration reached"
                break

    wall = time.perf_counter() - t0_wall
    if abort_reason and not abort_reason.startswith("duration"):
        raise RuntimeError(
            f"pitch-step run aborted: {abort_reason} "
            f"(tick {tick_idx}, {wall:.1f}s wall, ticks_per_sec={ticks_per_sec})"
        )

    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def _csv_name(rpm: float, ticks_per_sec: int) -> str:
    """Per-rate CSV filename (``pitch_transient_rpm<R>_t<ticks>.csv``)."""
    return f"pitch_transient_rpm{int(rpm)}_t{int(ticks_per_sec)}.csv"


def _load_config(config_path: str) -> Dict[str, Any]:
    """Load the pitch-transient YAML config (yaml imported lazily).

    Returns a flat dict with keys ``scenario, rpm, fin_deg, t_end,
    ticks_per_sec, world, fit_window`` (see ``configs/stage_HB_pitch.yaml``).
    """
    import yaml  # imported lazily (only needed on the run path)

    with open(config_path, "r") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"config {config_path} did not parse to a mapping")
    return cfg


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI: sweep ``ticks_per_sec``, write one CSV per rate.

    Reads the pitch-transient config, then for each rate in its
    ``ticks_per_sec`` list runs ``run_pitch_step`` (single rpm/fin_deg) and
    writes ``pitch_transient_rpm{rpm}_t{rate}.csv`` to ``--out-dir``. Prints
    ``[STARTED]`` / ``[PROGRESS t{rate}]`` / ``[DONE]`` sentinels for a progress
    poller.

    This is the only entry that touches holoocean — it requires the HoloOcean
    engine + GPU.

    Parameters
    ----------
    argv : sequence of str, optional
        CLI args (default ``sys.argv[1:]``).

    Returns
    -------
    int
        Process exit code (0 = all rates succeeded).
    """
    parser = argparse.ArgumentParser(
        description="Open-loop pitch-transient probe (no MPPI). "
        "Sweeps ticks_per_sec, one CSV per rate."
    )
    parser.add_argument(
        "--config", required=True,
        help="path to configs/stage_HB_pitch.yaml",
    )
    parser.add_argument(
        "--out-dir", required=True,
        help="directory to write per-rate CSVs into",
    )
    parser.add_argument(
        "--ticks", type=int, default=None, action="append",
        help="override the config ticks_per_sec list (repeatable); "
        "if given, replaces the YAML list",
    )
    parser.add_argument("--seed", type=int, default=0,
                        help="threaded for parity (unused — open-loop)")
    args = parser.parse_args(argv)

    cfg = _load_config(args.config)
    rpm = float(cfg.get("rpm", 900.0))
    fin_deg = float(cfg.get("fin_deg", 10.0))
    t_end = float(cfg.get("t_end", 30.0))
    world = str(cfg.get("world", WORLD_DEFAULT))
    package_name = str(cfg.get("package_name", PACKAGE_DEFAULT))
    spawn_depth = float(cfg.get("spawn_depth", SPAWN_DEPTH_DEFAULT))
    if args.ticks:
        tick_rates = [int(t) for t in args.ticks]
    else:
        tick_rates = [int(t) for t in cfg.get("ticks_per_sec", [30, 100, 300, 600])]

    import os

    os.makedirs(args.out_dir, exist_ok=True)

    print(
        f"[STARTED] pitch_transient sweep rpm={rpm} fin_deg={fin_deg} "
        f"t_end={t_end}s world={world} rates={tick_rates} out_dir={args.out_dir}",
        flush=True,
    )

    n_ok = 0
    for rate in tick_rates:
        t0 = time.perf_counter()
        df = run_pitch_step(
            rpm, fin_deg, t_end, rate,
            world=world, package_name=package_name,
            spawn_depth=spawn_depth, seed=args.seed,
        )
        out_path = os.path.join(args.out_dir, _csv_name(rpm, rate))
        df.to_csv(out_path, index=False)
        dt_wall = time.perf_counter() - t0
        n_ok += 1
        print(
            f"[PROGRESS t{rate}] wrote {out_path} "
            f"({len(df)} rows, {dt_wall:.1f}s wall)",
            flush=True,
        )

    print(
        f"[DONE] {n_ok}/{len(tick_rates)} rates written to {args.out_dir}",
        flush=True,
    )
    return 0


# No sim-executing __main__ here: this module imports holoocean (engine + GPU).
# The CLI entry is `python -m sim_holoocean.scenarios.pitch_transient --config …`
# which calls main(). (The pure-arithmetic fit self-test lives in
# sim_holoocean/analysis/pitch_fit.py, which imports no holoocean and is runnable
# without the engine.)
if __name__ == "__main__":  # pragma: no cover - requires the engine
    sys.exit(main())
