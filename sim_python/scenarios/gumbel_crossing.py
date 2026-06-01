"""Gumbel sigmoid 50%-cross probe (single MPPI tick at the κ-step onset).

The Gumbel double-exponential success curve (accompanying paper,
Sec. 3.3) is

    P_succ(Δ₃)  ≍  1 − exp(−exp(−Δ₃)),     Δ₃ := ½‖δu*‖²_{Σ⁻¹} − ln K

The 50%-cross is analytic: solving ``1 − e^{−e^{−Δ}} = 0.5`` gives
``Δ_3,50% = ln(1/ln 2) ≈ 0.36651`` (independently verified).

This probe maps a desired ``Δ_3_target`` to a ``κ_jump`` (holding ``K``,
``u_target``, ``Σ`` fixed) via the C3 closed form:

    D² = ½ · (κ_jump · u_target)² / σ²_r     (Σ diagonal, δu*=[0, κu])
    ⇒  κ_jump = sqrt(2 · σ²_r · (Δ_3_target + ln K)) / u_target

then runs one MPPI tick at the onset (same scaffold as c3_coverage) and
records a binary ``success_flag`` based on the empirical p_cover at this
single step. Aggregated across the parameter grid this gives the Gumbel
sigmoid `P_succ(Δ_3)` curve directly.

Method
------
1. Given ``(Δ_3_target, K, u_target, Σ)``, invert to ``κ_jump`` via the
   closed form above. If ``Δ_3_target + ln K < 0`` (i.e. D² < 0, no
   real solution), short-circuit to a flagged failure.
2. Sentinel: if the resulting ``κ_jump > κ_max(u_target)`` (C1 wall),
   flag ``c1_wall_violated=True`` and record the row anyway (these cells
   are filtered downstream).
3. Reuse the c3_coverage path/warm-up + single MPPI measurement tick.
4. ``success_flag`` = (single-rollout cost-quantile passes the C3
   budget). Concretely we use the empirical p_cover_emp from the K
   samples and compare to 0.5; this matches the Gumbel-sigmoid sampling
   distribution semantics.

Theory cites
------------
- Gumbel success curve ``P_succ(Δ₃) = 1 − exp(−exp(−Δ₃))`` and the C3
  tight near-necessary condition (accompanying paper, Sec. 3.3).
- Analytic 50%-cross Δ_3,50% = 0.36651 (independently verified).

This module is a pure scenario function — no parquet writes, no figure
plotting, no stdout outside the `__main__` smoke. The MC dispatcher
(`sim_python.mc.dispatcher`) calls `simulate_for_dispatcher` per grid row.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np

from sim_python.scenarios.c3_coverage import (
    _LEAD_IN_LEN,
    _N_WARM_UP_STEPS,
    simulate_c3_coverage,
)
from theory.delta_u_star import delta_u_star_closed_form
from theory.mahalanobis import mahalanobis_squared


# ---------------------------------------------------------------------------
# Δ_3 → κ_jump inversion (closed form).
# ---------------------------------------------------------------------------


def delta_3_to_kappa_jump(
    Delta_3_target: float,
    K: int,
    u_target: float,
    Sigma_diag: np.ndarray,
) -> float:
    """Solve ``½(κ·u)² / σ²_r − ln K = Δ_3_target`` for ``κ_jump``.

    Gumbel form (accompanying paper, Sec. 3.3): ``Δ_3 := D² − ln K`` where
    ``D² = ½‖δu*‖²_{Σ⁻¹} = ½(κu)²/σ²_r`` (only the yaw-rate channel
    contributes; δu*_u = 0). Inverting:

        κ_jump = sqrt(2 · σ²_r · (Δ_3_target + ln K)) / u_target

    Args:
        Delta_3_target: target Δ_3 (any sign).
        K: rollout count (≥ 2).
        u_target: surge speed (m/s).
        Sigma_diag: diagonal MPPI covariance ``(2,)`` = [σ²_u, σ²_r].

    Returns:
        ``κ_jump`` (1/m). Returns NaN if ``Δ_3 + ln K < 0`` (no real
        solution; D² would need to be negative).

    Theory cite: Gumbel inversion (accompanying paper, Sec. 3.3).
    """
    Sigma_diag = np.asarray(Sigma_diag, dtype=np.float64)
    sigma_r_sq = float(Sigma_diag[1])  # yaw-rate channel variance
    log_K = float(np.log(max(K, 2)))
    D2 = float(Delta_3_target) + log_K
    if D2 < 0.0:
        return float("nan")
    # D² = ½ · (κ·u)² / σ²_r  →  κ·u = sqrt(2·σ²_r·D²)
    kappa_u = float(np.sqrt(2.0 * sigma_r_sq * D2))
    return float(kappa_u / max(float(u_target), 1e-9))


# ---------------------------------------------------------------------------
# Failure result builder (for invalid Δ_3 → κ inversion).
# ---------------------------------------------------------------------------


def _failure_result(
    *,
    Delta_3_target: float,
    K: int,
    u_target: float,
    seed: int,
    H: int,
    status: str,
    kappa_jump_chosen: float = float("nan"),
    Delta_3_actual: float = float("nan"),
    D2_analytic: float = float("nan"),
    c1_wall_violated: bool = False,
    lambda_: float = float("nan"),
) -> Dict[str, Any]:
    """Uniform-shape failure dict for invalid inversions / runtime errors."""
    return {
        "Delta_3_target": float(Delta_3_target),
        "Delta_3_actual": float(Delta_3_actual),
        "K_commanded": int(K),
        "u_target": float(u_target),
        "seed": int(seed),
        "H": int(H),
        "kappa_jump_chosen": float(kappa_jump_chosen),
        "Sigma_scale_commanded": float("nan"),
        # --- C3 metrics ---------------------------------------------------
        "D2_analytic": float(D2_analytic),
        "D2_empirical": float("nan"),
        "p_cover_emp": float("nan"),
        "p_cover_theory": float("nan"),
        "log_ratio": float("nan"),
        # --- Gumbel-specific ---------------------------------------------
        "success_flag": False,
        # --- arc-only schema placeholders --------------------------------
        "sup_e_perp": float("nan"),
        "arc_sup_e_perp": float("nan"),
        "n_arc_steps": 0,
        "terminated_at_arc_complete": False,
        "lead_in_length": float(_LEAD_IN_LEN),
        # --- flags --------------------------------------------------------
        "c1_wall_violated": bool(c1_wall_violated),
        "collision_flag": True,
        "lost_flag": True,
        "final_x": float("nan"),
        "final_y": float("nan"),
        "final_psi": float("nan"),
        "n_steps": 0,
        "mppi_latency_p50": float("nan"),
        "mppi_latency_p90": float("nan"),
        "runtime_s": float("nan"),
        "status": str(status),
        "mppi_cost_std_mean": float("nan"),
        "lambda_temperature": float(lambda_),
    }


# ---------------------------------------------------------------------------
# Main scenario.
# ---------------------------------------------------------------------------


def simulate_gumbel_crossing(
    Delta_3_target: float,
    K: int,
    u_target: float,
    seed: int,
    phi_auv: Any,
    anchor_dict: Dict[str, Any],
    H: Optional[int] = None,
    Sigma_scale: float = 1.0,
    ball_radius_sq: float = 1.0,  # threaded to simulate_c3_coverage
    n_warm_up_steps: int = _N_WARM_UP_STEPS,
    dt: float = 0.01,
    lead_in_length: float = _LEAD_IN_LEN,
) -> Dict[str, Any]:
    """Gumbel sigmoid 50%-cross probe (single MPPI tick).

    Gumbel success curve (accompanying paper, Sec. 3.3):
    ``P_succ(Δ₃) = 1 − exp(−exp(−Δ₃))``. Inverts Δ_3_target → κ_jump
    (holding K, u_target, Σ fixed) and reuses ``simulate_c3_coverage``
    machinery for the single-tick measurement.

    Parameters
    ----------
    Delta_3_target : float
        Target Δ_3 := D² − ln K (the Gumbel x-axis).
    K : int
        MPPI rollout count.
    u_target : float
        Surge cruise (m/s).
    seed : int
        RNG seed.
    phi_auv : PhiAUV
    anchor_dict : dict
        Locked anchor (nominal_anchor.yaml shape).
    H : int, optional
        MPPI horizon override.
    Sigma_scale : float, default 1.0
        Multiplier on ``anchor.mppi_base.Sigma_diag_base``. The Δ_3 → κ_jump
        inversion uses the post-scale Σ.
    ball_radius_sq : float, default 1.0
        Squared Mahalanobis-ball radius forwarded to
        ``simulate_c3_coverage`` (default 1.0 reproduces the unit-ball
        Gumbel sigmoid).
    n_warm_up_steps : int, default 50
    dt : float, default 0.01
    lead_in_length : float, default 10.0

    Returns
    -------
    result : dict — Gumbel-specific fields + per-trajectory placeholders.

    Theory cite
    -----------
    Gumbel success curve and the C3 tight near-necessary condition
    (accompanying paper, Sec. 3.3).
    """
    # ---- 0. Resolve H + Σ from anchor ------------------------------------
    if H is None:
        H = int(anchor_dict.get("H", anchor_dict.get("mppi_base", {}).get("H", 20)))
    mppi_base = anchor_dict.get("mppi_base", {}) or {}
    Sigma_diag_base = np.asarray(
        mppi_base.get("Sigma_diag_base", [0.05, 0.05]), dtype=np.float64
    )
    Sigma_diag = Sigma_diag_base * float(Sigma_scale)
    lam = float(anchor_dict.get("lambda", mppi_base.get("lambda", 0.3)))

    # ---- 1. Invert Δ_3_target → κ_jump -----------------------------------
    kappa_jump = delta_3_to_kappa_jump(
        Delta_3_target=float(Delta_3_target),
        K=int(K),
        u_target=float(u_target),
        Sigma_diag=Sigma_diag,
    )
    if not np.isfinite(kappa_jump):
        return _failure_result(
            Delta_3_target=Delta_3_target,
            K=K,
            u_target=u_target,
            seed=seed,
            H=H,
            status="invalid_inversion:D2_negative",
            lambda_=lam,
        )

    # Sanity check Δ_3_actual via the closed form.
    delta_u_star_vec = delta_u_star_closed_form(
        kappa_jump=float(kappa_jump),
        u_target=float(u_target),
        phi_auv=phi_auv,
    )
    D2_analytic = float(mahalanobis_squared(delta_u_star_vec, Sigma_diag))
    log_K = float(np.log(max(int(K), 2)))
    Delta_3_actual = float(D2_analytic - log_K)

    # ---- 2. C1 wall sentinel -------------------------------------------
    kappa_max_u = float(phi_auv.kappa_max(u_target))
    c1_wall_violated = bool(abs(kappa_jump) > kappa_max_u)

    if c1_wall_violated:
        # Above C1 wall: report inversion + flag; no MPPI tick (saturation
        # would dominate the success_flag, contaminating the Gumbel sigmoid).
        return _failure_result(
            Delta_3_target=Delta_3_target,
            K=K,
            u_target=u_target,
            seed=seed,
            H=H,
            status="c1_wall_violated",
            kappa_jump_chosen=kappa_jump,
            Delta_3_actual=Delta_3_actual,
            D2_analytic=D2_analytic,
            c1_wall_violated=True,
            lambda_=lam,
        ) | {
            "Sigma_scale_commanded": float(Sigma_scale),
            # Gumbel theoretical prediction (still defined).
            "p_cover_theory": float(np.exp(-D2_analytic)),
        }

    # ---- 3. Delegate to simulate_c3_coverage (same single-tick scaffold) -
    try:
        c3_result = simulate_c3_coverage(
            kappa_jump=float(kappa_jump),
            Sigma_scale=float(Sigma_scale),
            K=int(K),
            u_target=float(u_target),
            seed=int(seed),
            phi_auv=phi_auv,
            anchor_dict=anchor_dict,
            H=int(H),
            ball_radius_sq=float(ball_radius_sq),
            n_warm_up_steps=int(n_warm_up_steps),
            dt=float(dt),
            lead_in_length=float(lead_in_length),
        )
    except Exception as exc:  # pragma: no cover
        return _failure_result(
            Delta_3_target=Delta_3_target,
            K=K,
            u_target=u_target,
            seed=seed,
            H=H,
            status=f"c3_coverage_fail:{exc!r}",
            kappa_jump_chosen=kappa_jump,
            Delta_3_actual=Delta_3_actual,
            D2_analytic=D2_analytic,
            lambda_=lam,
        )

    # ---- 4. Compute success_flag --------------------------------------
    # Gumbel sigmoid derivation (accompanying paper, Sec. 3.3):
    # success := at least 1 of K samples lands in unit Mahalanobis ball
    # of δu* (i.e., MPPI sample distribution "covers" the target deviation).
    # P_succ(Δ_3) = 1 − (1 − p_cover_single)^K ≈ 1 − exp(−K·exp(−D²))
    #             = 1 − exp(−exp(−Δ_3))  where Δ_3 = D² − ln K
    # 50%-cross: Δ_3 = ln(1/ln 2) ≈ 0.367.
    #
    # Empirical analogue: success_flag = (n_in_ball ≥ 1) where n_in_ball
    # is the K-sample count of in-ball samples. Equivalently
    # (p_cover_emp ≥ 1/K). This matches the "any sample covers" semantics
    # (NOT the p_cover ≥ 0.5 criterion, which is too strict — it would
    # shift the sigmoid 50%-cross by ln K · code_D²_factor relative to the
    # prediction).
    p_cover_emp = float(c3_result.get("p_cover_emp", 0.0))
    n_in_ball = int(c3_result.get("n_in_ball", 0))
    success_flag = bool(n_in_ball >= 1)
    status_c3 = str(c3_result.get("status", "unknown"))

    # ---- 5. Assemble final result -------------------------------------
    result = dict(c3_result)  # carry every C3 field forward
    result.update({
        # --- Gumbel-specific overrides / additions ----------------------
        "Delta_3_target": float(Delta_3_target),
        "Delta_3_actual": float(Delta_3_actual),
        "kappa_jump_chosen": float(kappa_jump),
        "success_flag": bool(success_flag),
        # Re-affirm key fields for clarity (already in c3_result but renamed).
        "Sigma_scale_commanded": float(Sigma_scale),
        "K_commanded": int(K),
        "ball_radius_sq": float(ball_radius_sq),
        # Status is inherited (e.g. "ok" / "singular"); keep c3 status.
        "status": status_c3,
    })
    return result


# ---------------------------------------------------------------------------
# Dispatcher entry.
# ---------------------------------------------------------------------------


def simulate_for_dispatcher(
    anchor_yaml_dict: Dict[str, Any],
    phi_auv: Any,
    seed: int,
) -> Dict[str, Any]:
    """Dispatcher-compatible entry: row+anchor dict → simulate_gumbel_crossing.

    Reads the Gumbel axes (``Delta_3_target``, ``K``, ``u_target``) from
    the merged row+anchor dict. Adds the per-trajectory schema
    placeholders so the schema validator passes.
    """
    sim_block = anchor_yaml_dict.get("sim", {}) or {}
    result = simulate_gumbel_crossing(
        Delta_3_target=float(anchor_yaml_dict["Delta_3_target"]),
        K=int(anchor_yaml_dict.get("K", 500)),
        u_target=float(anchor_yaml_dict.get("u_target", sim_block.get("u_target", 1.5))),
        seed=int(seed),
        phi_auv=phi_auv,
        anchor_dict=anchor_yaml_dict,
        H=int(anchor_yaml_dict.get("H", 20)),
        Sigma_scale=float(anchor_yaml_dict.get("Sigma_scale", 1.0)),
        ball_radius_sq=float(anchor_yaml_dict.get("ball_radius_sq", 1.0)),
        n_warm_up_steps=int(sim_block.get("n_warm_up_steps", _N_WARM_UP_STEPS)),
        dt=float(sim_block.get("dt", 0.01)),
        lead_in_length=float(sim_block.get("lead_in_length", _LEAD_IN_LEN)),
    )

    # --- per-trajectory schema placeholders ----------------------------
    result.setdefault(
        "lambda", float(anchor_yaml_dict.get("lambda", float("nan")))
    )
    result.setdefault(
        "Sigma_scale", float(anchor_yaml_dict.get("Sigma_scale", 1.0))
    )
    result.setdefault("K", int(anchor_yaml_dict.get("K", -1)))
    result.setdefault("H", int(anchor_yaml_dict.get("H", -1)))
    if "median_e_perp_abs" not in result:
        result["median_e_perp_abs"] = float("nan")
    if "mppi_latency_mean" not in result:
        result["mppi_latency_mean"] = result.get("mppi_latency_p50", 0.0)
    if "n_nan" not in result:
        result["n_nan"] = 0
    if "anchor_hash" not in result:
        result["anchor_hash"] = ""
    # Ensure ball_radius_sq is present on every row (failure path too).
    result.setdefault("ball_radius_sq", float(anchor_yaml_dict.get("ball_radius_sq", 1.0)))
    return result


# ---------------------------------------------------------------------------
# Module __main__ smoke.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import yaml
    from sim_python.models.phi_auv import PhiAUV

    phi = PhiAUV()
    _nom = yaml.safe_load(open("sim_python/configs/nominal_anchor.yaml"))
    smoke_anchor_dict = {
        "lambda": float(_nom["lambda"]),
        "Sigma_scale": 1.0,
        "K": int(_nom["K"]),
        "H": int(_nom["H"]),
        "mppi_base": {
            "Sigma_diag_base": [0.05, 0.05],
            "rollout_dt": float(_nom["rollout_dt"]),
            "cost_w": dict(_nom["cost_w"]),
        },
    }

    print(
        f"[gumbel_crossing smoke] u_target=1.5  phi.kappa_max(1.5)="
        f"{phi.kappa_max(1.5):.5f} 1/m"
    )
    print()

    # --- Smoke 1: closed-form inversion sanity --------------------------
    # Σ_diag_base=[0.05, 0.05], Sigma_scale=1.0 → σ²_r=0.05.
    # At K=500: ln K ≈ 6.2146. Target Δ_3=0 → D²=6.2146 → κ·u=sqrt(2·0.05·6.2146)=0.788
    # → κ = 0.788/1.5 = 0.525. Above C1 wall (0.140 at u=1.5).
    # Try Sigma_scale=0.5 → σ²_r=0.025; same Δ_3=0 → κ·u=sqrt(0.025·12.43)=0.558
    # → κ=0.371. Still above wall.
    # Use Sigma_scale=0.1 → σ²_r=0.005 → κ·u=sqrt(0.005·12.43)=0.249→κ=0.166 — still over.
    # Use Sigma_scale=0.05 → σ²_r=0.0025 → κ·u=0.176 → κ=0.118 — OK.
    Sigma_scale_smoke = 0.05
    K_smoke = 500
    Delta_3_target_smoke = 0.0
    Sigma_diag_smoke = np.array([0.05, 0.05]) * Sigma_scale_smoke
    kappa_check = delta_3_to_kappa_jump(
        Delta_3_target=Delta_3_target_smoke,
        K=K_smoke,
        u_target=1.5,
        Sigma_diag=Sigma_diag_smoke,
    )
    print(
        f"  [inversion] Δ_3={Delta_3_target_smoke:+.3f} K={K_smoke} "
        f"σ²_r={Sigma_diag_smoke[1]:.5f}  →  κ_jump={kappa_check:.5f} 1/m  "
        f"(C1 wall={phi.kappa_max(1.5):.4f})"
    )
    assert np.isfinite(kappa_check), f"κ_jump from inversion is NaN"
    # Verify the inversion: ½(κu)²/σ²_r − ln K should ≈ Δ_3_target.
    D2_check = 0.5 * (kappa_check * 1.5) ** 2 / Sigma_diag_smoke[1]
    Delta_3_check = D2_check - np.log(K_smoke)
    print(
        f"  round-trip check: D²={D2_check:.4f}  ln K={np.log(K_smoke):.4f}  "
        f"Δ_3_recovered={Delta_3_check:+.4f}  err={abs(Delta_3_check - Delta_3_target_smoke):.2e}"
    )
    assert abs(Delta_3_check - Delta_3_target_smoke) < 1e-6, (
        "inversion not consistent with closed-form D²"
    )

    # --- Smoke 2: Δ_3 = 0 full run (success_flag should be likely TRUE,
    #             P_succ(0) = 1 − e^{-1} ≈ 0.632). ----------------------
    print()
    t0 = time.perf_counter()
    result = simulate_gumbel_crossing(
        Delta_3_target=0.0,
        K=K_smoke,
        u_target=1.5,
        seed=42,
        phi_auv=phi,
        anchor_dict=smoke_anchor_dict,
        H=20,
        Sigma_scale=Sigma_scale_smoke,
        n_warm_up_steps=50,
        dt=0.01,
        lead_in_length=10.0,
    )
    wall = time.perf_counter() - t0
    print(
        f"  [Δ_3=0.0, K=500, u=1.5, Σ_s=0.05]  "
        f"κ_chosen={result['kappa_jump_chosen']:.5f}  "
        f"Δ_3_actual={result['Delta_3_actual']:+.4f}  "
        f"D²={result['D2_analytic']:.4f}  "
        f"p_cov_emp={result['p_cover_emp']:.4f}  "
        f"success={result['success_flag']}  "
        f"status={result['status']}  wall={wall:.2f}s"
    )
    assert result["status"] in ("ok", "c1_wall_violated"), (
        f"status: {result['status']}"
    )
    assert np.isfinite(result["Delta_3_actual"])

    # --- Smoke 3: Δ_3 = +1.5 (deep failure regime; success_flag likely FALSE) --
    print()
    result_hi = simulate_gumbel_crossing(
        Delta_3_target=1.5,
        K=K_smoke,
        u_target=1.5,
        seed=42,
        phi_auv=phi,
        anchor_dict=smoke_anchor_dict,
        H=20,
        Sigma_scale=Sigma_scale_smoke,
        n_warm_up_steps=50,
    )
    print(
        f"  [Δ_3=+1.5 high]  κ={result_hi['kappa_jump_chosen']:.5f}  "
        f"Δ_3_actual={result_hi['Delta_3_actual']:+.3f}  "
        f"p_cov_emp={result_hi['p_cover_emp']:.4f}  "
        f"success={result_hi['success_flag']}  status={result_hi['status']}"
    )

    # --- Smoke 4: dispatcher wrapper round-trip ------------------------
    print()
    print("[gumbel_crossing smoke] dispatcher wrapper test:")
    row_anchor = dict(smoke_anchor_dict)
    row_anchor.update({
        "Delta_3_target": 0.367,    # analytic 50%-cross
        "Sigma_scale": Sigma_scale_smoke,
        "K": 500,
        "u_target": 1.5,
        "sim": {
            "t_end": 5.0,
            "dt": 0.01,
            "n_warm_up_steps": 30,
            "lead_in_length": 10.0,
        },
    })
    res_d = simulate_for_dispatcher(row_anchor, phi, seed=123)
    for col in (
        "seed", "lambda", "Sigma_scale", "K", "H",
        "sup_e_perp", "median_e_perp_abs",
        "mppi_latency_p50", "mppi_latency_p90", "mppi_latency_mean",
        "runtime_s", "collision_flag", "lost_flag",
        "final_x", "final_y", "final_psi",
        "n_steps", "n_nan", "mppi_cost_std_mean",
        "anchor_hash", "status",
        # Gumbel-specific
        "Delta_3_target", "Delta_3_actual", "kappa_jump_chosen",
        "success_flag", "D2_analytic", "p_cover_emp",
    ):
        assert col in res_d, f"dispatcher result missing column {col!r}"
    print(
        f"  dispatcher OK: Δ_3_target={res_d['Delta_3_target']:+.3f}  "
        f"Δ_3_actual={res_d['Delta_3_actual']:+.4f}  "
        f"success={res_d['success_flag']}  status={res_d['status']}"
    )
    print("gumbel_crossing.py smoke PASS")
