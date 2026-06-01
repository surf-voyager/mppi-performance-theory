#!/usr/bin/env python3
"""HoloOcean environment probe (independently verified).

Standalone probe of the GPU host: prints `holoocean.__version__`,
`holoocean.installed_packages()`, and the GPU name + free memory (via
`nvidia-smi`). With `--make-world` it additionally performs a 5-tick headless
`holoocean.make()` / `reset()` / `tick()` loop on the benign Fossen torpedo
scenario and asserts the `DynamicsSensor` reading is finite — a minimal "the env
actually loads + steps" check (no MPPI, no control).

This script imports `holoocean` and therefore runs on the GPU host only (a box
without holoocean / GPU cannot run it). An acceptance check string-matches the
three banner fields (the HoloOcean version, the installed package list, the GPU
name) against the smoke log.

CLI: `python sim_holoocean/scripts/probe_remote.py [--make-world]`. Exit 0 on success.

HoloOcean 2.3 API:
- `holoocean.installed_packages()`
- `holoocean.make(scenario_cfg=..., show_viewport=False, ticks_per_sec=...,
   frames_per_sec=False)` → context-manager env
- `env.reset()` / `env.tick()` → state dict; `state["DynamicsSensor"]` 19-elem

Scenario dict from the published torpedo-AUV baseline study: world="OpenWater",
package="Ocean", agent TorpedoAUV / control_scheme=1 / fossen_model="torpedo" /
control_mode="manualControl" / actuator{CL_delta:3.0, deltaMax_fin_deg:15} /
dynamics{r_bg:[0,0,0], r_bb:[0,0,-0.04]} / DynamicsSensor{UseCOM:True,UseRPY:False}.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from typing import List


# Benign Fossen torpedo scenario constants (published torpedo-AUV baseline).
_WORLD = "OpenWater"
_PACKAGE = "Ocean"
_AGENT_TYPE = "TorpedoAUV"
_AGENT_NAME = "auv0"
_TICKS_PER_SEC = 100


def _build_probe_scenario() -> dict:
    """Return the benign Fossen torpedo scenario dict (probe variant).

    Matches the published torpedo-AUV baseline study's scenario (truth plant).
    Spawn at 10 m depth, zero attitude.
    """
    return {
        "name": "HA_probe_world",
        "world": _WORLD,
        "package_name": _PACKAGE,
        "main_agent": _AGENT_NAME,
        "ticks_per_sec": _TICKS_PER_SEC,
        "agents": [
            {
                "agent_name": _AGENT_NAME,
                "agent_type": _AGENT_TYPE,
                "control_scheme": 1,
                "fossen_model": "torpedo",
                "control_mode": "manualControl",
                "sensors": [
                    {
                        "sensor_type": "DynamicsSensor",
                        "configuration": {"UseCOM": True, "UseRPY": False},
                    }
                ],
                "actuator": {"CL_delta": 3.0, "deltaMax_fin_deg": 15},
                "dynamics": {"r_bg": [0.0, 0.0, 0.0], "r_bb": [0.0, 0.0, -0.04]},
                "location": [0.0, 0.0, -10.0],
                "rotation": [0.0, 0.0, 0.0],
            }
        ],
    }


def _print_gpu() -> bool:
    """Print `GPU: <name>, <free mem>` per device via nvidia-smi. Return success."""
    try:
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader"],
            stderr=subprocess.STDOUT,
            timeout=30,
        ).decode().strip()
        for line in gpu.splitlines():
            print(f"GPU: {line.strip()}", flush=True)
        return True
    except Exception as exc:
        print(f"GPU: <nvidia-smi unavailable: {type(exc).__name__}: {exc}>", flush=True)
        return False


def _probe_make_world() -> bool:
    """5-tick headless make/reset/tick; assert DynamicsSensor finite. Return ok.

    Builds the benign torpedo env, resets, and steps 5 ticks reading the
    19-element `DynamicsSensor`. Returns True iff every read is present + finite.
    """
    import numpy as np
    import holoocean

    scenario = _build_probe_scenario()
    print(
        f"[probe] make-world: world={_WORLD} package={_PACKAGE} "
        f"ticks_per_sec={_TICKS_PER_SEC} (5-tick headless)",
        flush=True,
    )
    with holoocean.make(
        scenario_cfg=scenario,
        show_viewport=False,
        ticks_per_sec=_TICKS_PER_SEC,
        frames_per_sec=False,
    ) as env:
        env.reset()
        for k in range(5):
            state = env.tick()
            dyn = state.get("DynamicsSensor")
            if dyn is None:
                print(f"[probe] FAIL: DynamicsSensor missing at tick {k}", flush=True)
                return False
            arr = np.asarray(dyn, dtype=float)
            if not np.all(np.isfinite(arr)):
                print(f"[probe] FAIL: DynamicsSensor non-finite at tick {k}: {arr}", flush=True)
                return False
            print(
                f"[probe] tick {k}: DynamicsSensor[0:3]={arr[:3].tolist()} finite OK",
                flush=True,
            )
    print("[probe] make-world OK (5 finite ticks)", flush=True)
    return True


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="probe_remote",
        description="HoloOcean version/GPU/world environment probe.",
    )
    p.add_argument(
        "--make-world",
        action="store_true",
        help="Also do a 5-tick headless make/reset/tick on the benign torpedo scenario.",
    )
    return p


def main() -> int:
    """Print version/packages/GPU (+ optional 5-tick world probe). Exit 0 on success.

    Returns
    -------
    code : int
        0 on success; 1 if the import / probe fails.
    """
    args = _build_argparser().parse_args()

    try:
        import holoocean
    except Exception as exc:
        print(f"[probe] FAIL: cannot import holoocean: {type(exc).__name__}: {exc}", flush=True)
        return 1

    # Banner — string-matched by the acceptance check.
    try:
        packages = holoocean.installed_packages()
    except Exception as exc:
        packages = f"<installed_packages error: {exc}>"
    print(f"HoloOcean {holoocean.__version__} {packages}", flush=True)

    gpu_ok = _print_gpu()

    if args.make_world:
        try:
            world_ok = _probe_make_world()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"[probe] FAIL: make-world raised {type(exc).__name__}: {exc}", flush=True)
            return 1
        if not world_ok:
            return 1

    # GPU absence alone does not fail the probe (version banner is the core check),
    # but we surface it for the acceptance check.
    if not gpu_ok:
        print("[probe] WARN: GPU query failed (banner still printed).", flush=True)

    print("[probe] DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
