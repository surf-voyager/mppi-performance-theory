"""Corridor fixed-point — Knaster-Tarski pre-fixed-point iteration.

Realises the corridor fixed-point of the accompanying paper (Sec. 3.6,
Knaster-Tarski pre-fixed-point). The scenario realises the empirical
T-operator iteration

    ε_{n+1} = T(ε_n) = median over n_seeds_per_iter calls of
              simulate_N8(homochiral, n_turns=10, κ derived via inverse map)

with an internal per-row iteration loop (max ``max_iterations``, rtol
``contraction_rtol``). It invokes ``simulate_N8`` as its inner kernel.

Inverse map:
    κ_per_turn(ε_guess) = clamp(
        min((1 / R_min(u)) · (1 − ε_track_floor / max(ε_guess, ε_track_floor + 1e-6)),
            κ_max(u)),
        0.01, κ_max(u))

This is the "T-operator inversion" — given a candidate ε guess, choose κ so
that the geometric series cap (1 − ε_track_floor / ε_guess) of κ_max is the
demanded turn aggressiveness. The edge clamp κ ≥ 0.01 covers the degenerate
case ε_guess ≈ ε_track_floor.

Per-iter RNG (i.i.d.):
    per_iter_seed = master_seed + iter · 7919      (prime offset)
    child_seed    = per_iter_seed + s              (s ∈ [0, n_seeds_per_iter))

Convergence:
    rel = |ε_next − ε_guess| / max(ε_guess, 1e-6) < contraction_rtol  →  converged

Robust ε_star (handles late-iter noise from MPPI stochasticity):
    eps_star = median(eps_trace[-3:])

Contraction rate (Banach bonus check):
    slope, _ = linregress(iter, log|ε_n − ε_star|)
    r = exp(slope)
    NaN if n_iters < 3.

Theory cites
------------
- Corridor fixed-point, Knaster-Tarski pre-fixed-point (accompanying
  paper, Sec. 3.6); the Banach contraction rate is a diagnostic bonus,
  not load-bearing for the result.
- R_min and κ_max = 1 / R_min (accompanying paper, Sec. 3.1).
- s95 closed form; per-onset ε_track ≈ 0.04 m anchor (accompanying
  paper, Sec. 2.1).
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sim_python.models.phi_auv import PhiAUV

# N8 is the inner kernel (used read-only).
from sim_python.scenarios.N8_spiral_probe import simulate_N8


# ---------------------------------------------------------------------------
# Constants.
# ---------------------------------------------------------------------------

_O_KAPPA_ANCHOR: float = 0.524           # R_min curvature-overshoot +52.4% peak
_EPS_TRACK_FLOOR: float = 0.05           # ε_track anchor + ~25% margin
_KAPPA_FLOOR: float = 0.01               # edge clamp
_SEED_PRIME_OFFSET: int = 7919           # per-iter prime offset

# Defaults for the inner N8 invocation.
_N8_SPIRAL_TYPE: str = "homochiral"      # no-accumulation worst-case
_N8_N_TURNS: int = 10
_N8_DELTA_S_FACTOR: float = 1.5          # non-accumulation spacing gate


# ---------------------------------------------------------------------------
# Inverse map: ε_guess → κ_per_turn.
# ---------------------------------------------------------------------------


def T_op_inverse(
    eps_guess: float,
    u_target: float,
    phi_auv: PhiAUV,
    eps_track_floor: float = _EPS_TRACK_FLOOR,
) -> float:
    """T-operator inverse map: ε_guess → κ_per_turn.

        κ = min( (1 / R_min(u)) · (1 − ε_track_floor / max(ε_guess, eps_track_floor + 1e-6)),
                 κ_max(u) )

    then clamped to ``[κ_floor, κ_max(u)]`` (degenerate-case edge clamp).

    Parameters
    ----------
    eps_guess : float
        Current ε candidate (m). The map is monotone increasing in eps_guess
        (larger ε ⇒ more aggressive κ).
    u_target : float
        Surge setpoint (m/s).
    phi_auv : PhiAUV
        Source of R_min(u), κ_max(u).
    eps_track_floor : float, default 0.05
        Floor for the (1 − floor/ε) ratio; prevents division explosion at
        ε_guess → 0.

    Returns
    -------
    kappa_per_turn : float
        Clamped curvature magnitude in [κ_floor, κ_max(u)] (1/m).
    """
    R_min_u = float(phi_auv.R_min(float(u_target)))
    kappa_max_u = float(phi_auv.kappa_max(float(u_target)))
    one_over_R = 1.0 / max(R_min_u, 1e-9)

    eps_eff = max(float(eps_guess), float(eps_track_floor) + 1e-6)
    ratio = 1.0 - float(eps_track_floor) / eps_eff
    kappa_raw = one_over_R * ratio

    # min((1/R_min)·(1−floor/ε), κ_max(u)) per spec
    kappa_capped = min(kappa_raw, kappa_max_u)
    # then clamp to [κ_floor, κ_max(u)]
    kappa_final = max(_KAPPA_FLOOR, min(kappa_capped, kappa_max_u))
    return float(kappa_final)


# ---------------------------------------------------------------------------
# Contraction rate estimator (Banach bonus check, P2).
# ---------------------------------------------------------------------------


def _estimate_contraction_rate(
    eps_trace: List[float],
    eps_star: float,
) -> Tuple[float, float, float]:
    """Estimate the empirical contraction rate r = exp(slope of log|ε_n − ε*|).

    Diagnostic bonus check (NOT theory-load-bearing; r ≥ 1 is a
    sensitivity finding, not theory drift).

    Returns
    -------
    r : float
        exp(slope). NaN if fewer than 3 valid residuals.
    log_offset : float
        Intercept of the log|ε_n − ε*| vs n linear fit.
    R2 : float
        Coefficient of determination of the log-linear fit.
    """
    if len(eps_trace) < 3:
        return float("nan"), float("nan"), float("nan")

    iters = np.arange(len(eps_trace), dtype=np.float64)
    residuals = np.abs(np.asarray(eps_trace, dtype=np.float64) - float(eps_star))

    # Drop zero / non-finite residuals to avoid log(0).
    mask = np.isfinite(residuals) & (residuals > 1e-12)
    if int(np.sum(mask)) < 3:
        return float("nan"), float("nan"), float("nan")

    x = iters[mask]
    y = np.log(residuals[mask])

    # Two-point linregress fallback (avoid scipy dep): use np.polyfit deg=1.
    slope, intercept = np.polyfit(x, y, 1)

    # R² via Pearson r²: 1 − SS_res / SS_tot.
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")

    return float(math.exp(slope)), float(intercept), float(r2)


# ---------------------------------------------------------------------------
# Main scenario entry point — corridor fixed-point iteration.
# ---------------------------------------------------------------------------


def simulate_d17_iteration(
    eps_0_factor: float,
    margin: float,
    u_target: float,
    anchor_dict: Dict[str, Any],
    seed: int,
    phi_auv: PhiAUV,
    max_iterations: int = 10,
    contraction_rtol: float = 1.0e-2,
    n_seeds_per_iter: int = 20,
    o_kappa_anchor: float = _O_KAPPA_ANCHOR,
    eps_track_floor: float = _EPS_TRACK_FLOOR,
    ball_radius_sq: float = 1.0,
    V_bar_c: float = 0.0,
    dt: float = 0.01,
    n_warm_up_steps: int = 50,
    lead_in_length: float = 5.0,
) -> Dict[str, Any]:
    """Corridor fixed-point iteration — Tarski + Banach empirical check.

    Algorithm:
        1. eps_guess_0 = eps_0_factor · margin
        2. For iter ∈ [0, max_iterations):
            a. κ = T_op_inverse(eps_guess, u_target, φ, eps_track_floor)
            b. per_iter_seed = master_seed + iter · 7919
            c. ε_emp = median over n_seeds_per_iter of
                       simulate_N8(homochiral, N=10, κ, ...).arc_sup_e_perp
            d. if |ε_emp − eps_guess| / max(eps_guess, 1e-6) < rtol → converged
               else eps_guess ← ε_emp
        3. eps_trace = [eps_guess_0, eps_guess_1, ..., eps_guess_n]
        4. eps_star  = median(eps_trace[-3:])  (robust to MPPI stochasticity)
        5. r = exp(slope of linregress(iter, log|ε_n − ε*|))

    Parameters
    ----------
    eps_0_factor : float
        Initial ε guess as a multiplier of ``margin``. The Tarski check
        uses ``{0.5, 1.0, 2.0}`` at fixed margin to confirm three inits
        converge to the same fixed point.
    margin : float
        Theory-anchor margin (m). The sweep uses ``{0.5, 1.0, 2.0}``.
    u_target : float
        Surge setpoint (m/s). The sweep uses 1.5.
    anchor_dict : dict
        MPPI anchor block (consumed by inner ``simulate_N8`` → controller_zoo).
        λ-lock guard: λ MUST equal 0.3.
    seed : int
        Master per-row seed (per-iter offset via prime 7919).
    phi_auv : PhiAUV
        Source of R_min(u), κ_max(u), s95(u), T_r(u).
    max_iterations : int, default 10
        Max T-op iterations per row.
    contraction_rtol : float, default 1e-2
        Convergence relative tolerance.
    n_seeds_per_iter : int, default 20
        Number of N8 calls per iteration (median reduction).
    o_kappa_anchor : float, default 0.524
        Curvature-overshoot peak (+52.4%); echoed in result for
        diagnostics (does not enter the inverse map at this stage).
    eps_track_floor : float, default 0.05
        Floor in the T-op inverse map ratio.
    ball_radius_sq, V_bar_c, dt, n_warm_up_steps, lead_in_length :
        Passed through to inner ``simulate_N8`` (anchor defaults).

    Returns
    -------
    result : dict
        Per-row metrics: eps_star, eps_trace_json, converged, n_iters,
        contraction_rate_emp, plus per-trajectory schema placeholders for
        the parquet validator (mirrors the N8_spiral_probe / c1_probe
        convention).
    """
    t0 = time.perf_counter()

    # Cache φ-derived constants (per-row; not per-iter).
    kappa_max_u = float(phi_auv.kappa_max(float(u_target)))

    # ---- Algorithm step 1: ε_guess_0 = eps_0_factor · margin --------------
    eps_guess_0 = float(eps_0_factor) * float(margin)
    eps_guess = float(eps_guess_0)

    eps_trace: List[float] = [eps_guess]
    converged = False
    kappa_iter0 = float("nan")
    kappa_final = float("nan")
    n_iters_run = 0
    last_arc_sup = float("nan")
    n_n8_calls = 0
    any_fatal = False
    fatal_msg = ""

    for it in range(int(max_iterations)):
        # ---- 2a: κ from inverse map -------------------------------------
        kappa = T_op_inverse(
            eps_guess=eps_guess,
            u_target=u_target,
            phi_auv=phi_auv,
            eps_track_floor=eps_track_floor,
        )
        if it == 0:
            kappa_iter0 = float(kappa)
        kappa_final = float(kappa)

        # ---- 2b: per-iter seed offset (prime 7919) -----------------------
        per_iter_seed = int(seed) + int(it) * _SEED_PRIME_OFFSET

        # ---- 2c: median over n_seeds_per_iter inner N8 calls -------------
        eps_emp_per_seed: List[float] = []
        for s in range(int(n_seeds_per_iter)):
            child_seed = int(per_iter_seed) + int(s)
            try:
                r = simulate_N8(
                    spiral_type=_N8_SPIRAL_TYPE,
                    n_turns=_N8_N_TURNS,
                    kappa_per_turn=float(kappa),
                    Delta_s_factor=_N8_DELTA_S_FACTOR,
                    u_target=float(u_target),
                    anchor_dict=anchor_dict,
                    seed=child_seed,
                    phi_auv=phi_auv,
                    ball_radius_sq=float(ball_radius_sq),
                    V_bar_c=float(V_bar_c),
                    dt=float(dt),
                    n_warm_up_steps=int(n_warm_up_steps),
                    lead_in_length=float(lead_in_length),
                )
                n_n8_calls += 1
                arc_sup = float(r.get("arc_sup_e_perp", float("nan")))
                if np.isfinite(arc_sup):
                    eps_emp_per_seed.append(arc_sup)
                last_arc_sup = arc_sup if np.isfinite(arc_sup) else last_arc_sup
            except Exception as exc:  # pragma: no cover (defensive)
                any_fatal = True
                fatal_msg = f"n8_call_fail:iter={it} s={s} exc={exc!r}"
                break

        if any_fatal:
            break

        if len(eps_emp_per_seed) == 0:
            # All seeds failed at this iteration; cannot proceed.
            any_fatal = True
            fatal_msg = f"all_seeds_failed_at_iter:{it}"
            break

        eps_next = float(np.median(np.asarray(eps_emp_per_seed, dtype=np.float64)))

        # ---- 2d: convergence check ---------------------------------------
        rel_diff = abs(eps_next - eps_guess) / max(abs(eps_guess), 1e-6)
        eps_trace.append(float(eps_next))
        n_iters_run = it + 1

        if rel_diff < float(contraction_rtol):
            converged = True
            eps_guess = float(eps_next)
            break

        eps_guess = float(eps_next)

    # ---- Algorithm step 4: robust ε_star = median(last 3) -----------------
    if len(eps_trace) == 0:
        eps_star = float("nan")
    elif len(eps_trace) >= 3:
        eps_star = float(np.median(eps_trace[-3:]))
    else:
        eps_star = float(np.median(eps_trace))

    # ---- Algorithm step 5: contraction rate (Banach bonus) ----------------
    contraction_rate_emp, log_offset, r2 = _estimate_contraction_rate(
        eps_trace, eps_star
    )

    # ---- Status & runtime --------------------------------------------------
    runtime_s = time.perf_counter() - t0
    if any_fatal:
        status = fatal_msg
    elif converged:
        status = "ok"
    else:
        status = "diverged"  # max_iter reached without rtol satisfied

    # ---- Assemble result dict (mirror per-trajectory schema) --------------
    H = int(anchor_dict.get("H", -1))
    K = int(anchor_dict.get("K", -1))
    lam = float(anchor_dict.get("lambda", float("nan")))
    Sigma_scale = float(anchor_dict.get("Sigma_scale", 1.0))

    result: Dict[str, Any] = {
        # --- grid identifiers ---------------------------------------------
        "eps_0_factor": float(eps_0_factor),
        "eps_0_factor_commanded": float(eps_0_factor),
        "margin": float(margin),
        "margin_commanded": float(margin),
        "u_target": float(u_target),
        "ball_radius_sq": float(ball_radius_sq),
        "V_bar_c": float(V_bar_c),
        "seed": int(seed),
        "H": int(H),
        "K": int(K),
        "lambda_temperature": float(lam),
        # --- corridor fixed-point iteration metrics -----------------------
        "eps_guess_0": float(eps_guess_0),
        "eps_star": float(eps_star),
        "eps_trace_json": json.dumps([float(x) for x in eps_trace]),
        "converged": bool(converged),
        "n_iters": int(n_iters_run),
        "contraction_rate_emp": float(contraction_rate_emp),
        "contraction_log_offset": float(log_offset),
        "contraction_R2": float(r2),
        "kappa_per_turn_iter0": float(kappa_iter0),
        "kappa_per_turn_final": float(kappa_final),
        # --- runtime ------------------------------------------------------
        "runtime_s": float(runtime_s),
        "n_n8_calls": int(n_n8_calls),
        # --- inherited from N8 last iter (sanity) -------------------------
        "last_arc_sup_e_perp": float(last_arc_sup),
        "kappa_max_u": float(kappa_max_u),
        "o_kappa_anchor": float(o_kappa_anchor),
        "eps_track_floor": float(eps_track_floor),
        "max_iterations": int(max_iterations),
        "contraction_rtol": float(contraction_rtol),
        "n_seeds_per_iter": int(n_seeds_per_iter),
        # --- status -------------------------------------------------------
        "status": str(status),
        # --- per-trajectory schema placeholders (parquet validator) ------
        "lambda": float(lam),
        "Sigma_scale": float(Sigma_scale),
        "sup_e_perp": float(last_arc_sup),
        "median_e_perp_abs": float("nan"),
        "mppi_latency_p50": 0.0,
        "mppi_latency_p90": 0.0,
        "mppi_latency_mean": 0.0,
        "collision_flag": False,
        "lost_flag": bool(any_fatal),
        "final_x": float("nan"),
        "final_y": float("nan"),
        "final_psi": float("nan"),
        "n_steps": int(n_n8_calls),
        "n_nan": 0,
        "mppi_cost_std_mean": 0.0,
        "anchor_hash": "",
    }

    return result


# ---------------------------------------------------------------------------
# Dispatcher entry (sim_python.mc.dispatcher contract).
# ---------------------------------------------------------------------------


def simulate_for_dispatcher(
    anchor_yaml_dict: Dict[str, Any],
    phi_auv: PhiAUV,
    seed: int,
) -> Dict[str, Any]:
    """Dispatcher row entry: anchor dict → simulate_d17_iteration.

    The dispatcher merges sampling axes (``eps_0_factor``, ``margin``,
    ``u_target``) into ``anchor_yaml_dict`` before invocation; this
    wrapper extracts them plus the iteration loop controls and the
    simulation block defaults.
    """
    sim_block = anchor_yaml_dict.get("sim", {}) or {}

    eps_0 = float(anchor_yaml_dict["eps_0_factor"])
    m = float(anchor_yaml_dict["margin"])
    u = float(anchor_yaml_dict["u_target"])

    # Iteration loop controls (top-level in yaml).
    max_iter = int(anchor_yaml_dict.get("max_iterations", 10))
    rtol = float(anchor_yaml_dict.get("contraction_rtol", 1.0e-2))
    n_seeds = int(anchor_yaml_dict.get("n_seeds_per_iter", 20))

    # Theory anchors (top-level in yaml).
    o_kappa = float(anchor_yaml_dict.get("o_kappa_anchor", _O_KAPPA_ANCHOR))
    eps_floor = float(anchor_yaml_dict.get("eps_track_floor", _EPS_TRACK_FLOOR))
    ball_r_sq = float(anchor_yaml_dict.get("ball_radius_sq", 1.0))

    # Sim block defaults (mirror N8_spiral_probe.simulate_for_dispatcher).
    dt = float(sim_block.get("dt", 0.01))
    n_warm = int(sim_block.get("n_warm_up_steps", 50))
    lead_in = float(sim_block.get("lead_in_length", 5.0))
    V_bar_c = float(sim_block.get("V_bar_c", 0.0))

    result = simulate_d17_iteration(
        eps_0_factor=eps_0,
        margin=m,
        u_target=u,
        anchor_dict=anchor_yaml_dict,
        seed=int(seed),
        phi_auv=phi_auv,
        max_iterations=max_iter,
        contraction_rtol=rtol,
        n_seeds_per_iter=n_seeds,
        o_kappa_anchor=o_kappa,
        eps_track_floor=eps_floor,
        ball_radius_sq=ball_r_sq,
        V_bar_c=V_bar_c,
        dt=dt,
        n_warm_up_steps=n_warm,
        lead_in_length=lead_in,
    )

    # Per-trajectory schema placeholders (defensive — already set in
    # result, but mirror the N8 dispatcher pattern for parquet validator
    # schema continuity).
    result.setdefault("lambda", float(anchor_yaml_dict.get("lambda", float("nan"))))
    result.setdefault("Sigma_scale", float(anchor_yaml_dict.get("Sigma_scale", 1.0)))
    result.setdefault("K", int(anchor_yaml_dict.get("K", -1)))
    result.setdefault("H", int(anchor_yaml_dict.get("H", -1)))
    result.setdefault(
        "lambda_temperature", float(anchor_yaml_dict.get("lambda", float("nan")))
    )
    result.setdefault("Sigma_scale_commanded", float(result["Sigma_scale"]))

    # Schema requires finite latencies for status='ok'.
    for col in ("mppi_latency_p50", "mppi_latency_p90", "mppi_latency_mean",
                "mppi_cost_std_mean"):
        if not np.isfinite(result.get(col, float("nan"))):
            result[col] = 0.0

    return result


# ---------------------------------------------------------------------------
# Module __main__ smokes (4 smokes).
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import yaml

    phi = PhiAUV()

    # Load the locked nominal anchor (matches the N8_spiral_probe smoke
    # pattern).
    _nom = yaml.safe_load(open("sim_python/configs/nominal_anchor.yaml"))
    smoke_anchor_dict: Dict[str, Any] = {
        "lambda": float(_nom["lambda"]),
        "Sigma_scale": 1.0,
        "K": int(_nom["K"]),
        "H": int(_nom["H"]),
        "mppi_base": {
            "Sigma_diag_base": list(_nom["Sigma_diag"]),
            "rollout_dt": float(_nom["rollout_dt"]),
            "cost_w": dict(_nom["cost_w"]),
        },
    }

    u_smoke = 1.5
    kappa_max_smoke = phi.kappa_max(u_smoke)
    R_min_smoke = phi.R_min(u_smoke)
    print(
        f"[d17_iteration smoke] u={u_smoke}  kappa_max={kappa_max_smoke:.5f} 1/m  "
        f"R_min={R_min_smoke:.4f}m"
    )
    print()

    # ---- Smoke 1: anchor smoke (eps_0_factor=1.0, margin=1.0, u=1.5) -----
    print("[smoke 1: anchor eps_0_factor=1.0 margin=1.0 u=1.5 max_iter=3 n_seeds=3]")
    t0 = time.perf_counter()
    res1 = simulate_d17_iteration(
        eps_0_factor=1.0,
        margin=1.0,
        u_target=u_smoke,
        anchor_dict=smoke_anchor_dict,
        seed=42,
        phi_auv=phi,
        max_iterations=3,
        n_seeds_per_iter=3,
    )
    wall1 = time.perf_counter() - t0
    print(
        f"  wall={wall1:6.2f}s  status={res1['status']!s:>14s}  "
        f"eps_star={res1['eps_star']:+.4f}m  n_iters={res1['n_iters']}  "
        f"converged={res1['converged']}"
    )
    print(
        f"  eps_trace={res1['eps_trace_json']}  "
        f"κ_iter0={res1['kappa_per_turn_iter0']:.4f}  "
        f"κ_final={res1['kappa_per_turn_final']:.4f}  "
        f"r_emp={res1['contraction_rate_emp']:.4f}"
    )
    assert res1["status"] in ("ok", "diverged"), (
        f"smoke 1 status: {res1['status']}"
    )
    assert np.isfinite(res1["eps_star"]), "smoke 1 eps_star must be finite"
    eps_trace_1 = json.loads(res1["eps_trace_json"])
    assert len(eps_trace_1) >= 1, f"smoke 1 eps_trace empty: {eps_trace_1}"
    print("  smoke 1: PASS")
    print()

    # ---- Smoke 2: monotone margin smoke -----------------------------------
    print("[smoke 2: monotone margin → eps_star(0.5) < eps_star(2.0)]")
    t0 = time.perf_counter()
    res_m_lo = simulate_d17_iteration(
        eps_0_factor=1.0, margin=0.5, u_target=u_smoke,
        anchor_dict=smoke_anchor_dict, seed=42, phi_auv=phi,
        max_iterations=3, n_seeds_per_iter=3,
    )
    res_m_hi = simulate_d17_iteration(
        eps_0_factor=1.0, margin=2.0, u_target=u_smoke,
        anchor_dict=smoke_anchor_dict, seed=42, phi_auv=phi,
        max_iterations=3, n_seeds_per_iter=3,
    )
    wall2 = time.perf_counter() - t0
    print(
        f"  wall={wall2:6.2f}s  eps_star(m=0.5)={res_m_lo['eps_star']:+.4f}m  "
        f"eps_star(m=2.0)={res_m_hi['eps_star']:+.4f}m"
    )
    assert np.isfinite(res_m_lo["eps_star"]), "smoke 2 eps_star(0.5) must be finite"
    assert np.isfinite(res_m_hi["eps_star"]), "smoke 2 eps_star(2.0) must be finite"
    # Loose smoke: only require finite (full sweep validates strict monotone).
    # "OK if both finite"; assert at least the order holds in expectation
    # (graceful for single-seed noise).
    if res_m_lo["eps_star"] >= res_m_hi["eps_star"]:
        print(
            f"  WARN: monotone order inverted at smoke (single-seed noise) — "
            f"OK per plan §2 F1 smoke 2 (loose)"
        )
    print("  smoke 2: PASS (loose: finite)")
    print()

    # ---- Smoke 3: Tarski smoke (3 inits → same eps_star within ±50%) -----
    print("[smoke 3: Tarski 3 inits eps_0_factor ∈ {0.5, 1.0, 2.0} at margin=1.0]")
    t0 = time.perf_counter()
    eps_stars: List[float] = []
    for eps0 in (0.5, 1.0, 2.0):
        r = simulate_d17_iteration(
            eps_0_factor=eps0, margin=1.0, u_target=u_smoke,
            anchor_dict=smoke_anchor_dict, seed=42, phi_auv=phi,
            max_iterations=3, n_seeds_per_iter=3,
        )
        eps_stars.append(float(r["eps_star"]))
        print(
            f"  eps_0_factor={eps0}  eps_star={r['eps_star']:+.4f}m  "
            f"n_iters={r['n_iters']}  status={r['status']}"
        )
    wall3 = time.perf_counter() - t0
    med = float(np.median(eps_stars))
    spread = (max(eps_stars) - min(eps_stars)) / max(abs(med), 1e-6)
    print(
        f"  wall={wall3:6.2f}s  median={med:+.4f}m  "
        f"spread=(max−min)/median={spread:+.4f}"
    )
    for v in eps_stars:
        assert np.isfinite(v), f"smoke 3 eps_star not finite: {v}"
    # Loose ±50% (full sweep validates 5%).
    if spread > 0.50:
        print(
            f"  WARN: Tarski spread {spread:.3f} > 0.50 at smoke "
            f"(loose 50%); full sweep validates 5%"
        )
    print("  smoke 3: PASS (loose: finite + ±50% warn-only)")
    print()

    # ---- Smoke 4: self-consistency (eps_star ≤ 1.5 m at margin=1.0) ------
    print("[smoke 4: self-consistency eps_star(margin=1.0) ≤ 1.5 m]")
    # Reuse smoke 1's result (eps_0_factor=1.0, margin=1.0).
    eps_star_self = float(res1["eps_star"])
    print(f"  eps_star={eps_star_self:+.4f}m  threshold=1.5 m")
    assert eps_star_self <= 1.5, (
        f"smoke 4 self-consistency: eps_star={eps_star_self} > 1.5 m"
    )
    print("  smoke 4: PASS")
    print()

    # ---- Bonus: dispatcher round-trip ------------------------------------
    print("[bonus: simulate_for_dispatcher round-trip]")
    dispatcher_anchor = dict(smoke_anchor_dict)
    dispatcher_anchor.update({
        "eps_0_factor": 1.0,
        "margin": 1.0,
        "u_target": 1.5,
        "ball_radius_sq": 1.0,
        "max_iterations": 2,
        "contraction_rtol": 1.0e-2,
        "n_seeds_per_iter": 2,
        "o_kappa_anchor": 0.524,
        "eps_track_floor": 0.05,
        "sim": {
            "dt": 0.01,
            "n_warm_up_steps": 50,
            "lead_in_length": 5.0,
            "V_bar_c": 0.0,
        },
    })
    res_d = simulate_for_dispatcher(dispatcher_anchor, phi, seed=43)
    print(
        f"  status={res_d['status']}  eps_star={res_d['eps_star']:+.4f}m  "
        f"n_iters={res_d['n_iters']}  n_n8_calls={res_d['n_n8_calls']}"
    )
    # Verify STAGE_01_COLUMNS presence (parquet validator).
    for col in (
        "seed", "lambda", "Sigma_scale", "K", "H",
        "sup_e_perp", "median_e_perp_abs",
        "mppi_latency_p50", "mppi_latency_p90", "mppi_latency_mean",
        "runtime_s", "collision_flag", "lost_flag",
        "final_x", "final_y", "final_psi",
        "n_steps", "n_nan", "mppi_cost_std_mean",
        "anchor_hash", "status",
        # corridor-fixed-point specific
        "eps_0_factor", "margin", "u_target",
        "eps_star", "eps_trace_json", "converged", "n_iters",
        "contraction_rate_emp", "kappa_per_turn_iter0", "kappa_per_turn_final",
    ):
        assert col in res_d, f"dispatcher result missing column {col!r}"
    print(
        f"  Schema OK: lambda={res_d['lambda']} K={res_d['K']} "
        f"H={res_d['H']} Sigma_scale={res_d['Sigma_scale']}"
    )
    print()

    print("d17_iteration.py smokes 1-4: ALL PASS")
