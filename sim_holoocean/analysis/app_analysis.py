"""Trackability-oracle applications (①②③) under HoloOcean Fossen truth.

Re-analyzes the 60-cell MPPI-on-Fossen grid through the three application lenses
of the feasibility theory (accompanying paper, Sec. 6):

  ① constraint-aware planner value: a feasible path (κ inside C1) tracks to
     `sup|e_⊥| ≤ ε`; a naive/infeasible path (κ beyond the practical Fossen
     limit) leaves the corridor (lost). The gap is the planner value.
  ② Δ₃-crossing correctness: success probability `P_succ(κ)=1−ρ_fail(κ)` forms a
     sigmoid crossing 0.5 near the C1 wall `κ_max(u)=1/R_min(u)`. The Gumbel
     50%-cross closed-form anchor is `Δ₃=ln(1/ln 2)=0.36651`.
  ③ corridor no-collision: feasible cells stay within a corridor of half-width
     ε(C); `sup|e_⊥|` < half-width = no collision.

Closed-form anchors ONLY — this module does NOT import any fitted Gumbel
`curve_fit` artifact. `κ_max(u)` comes from the shared
`sim_python.models.phi_auv.PhiAUV` closed form (accompanying paper, Sec. 3.1).

Reads the summary parquet as data only.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

#: Gumbel double-exponential sigmoid 50%-crossing closed-form anchor
#: (accompanying paper, Sec. 3.3): P_succ = 1−exp(−exp(−Δ₃)) = 0.5 at
#: Δ₃ = ln(1/ln 2) = 0.36651 (computed from closed form, not a fit).
GUMBEL_HALF_CROSS_DELTA3: float = float(np.log(1.0 / np.log(2.0)))  # 0.36651


def app1_constraint_value(
    summary, *, kappa_feasible: float = 0.10, kappa_infeasible: float = 0.27,
    u_target: float = 1.5,
) -> Dict[str, Any]:
    """① Feasible vs infeasible path A/B at fixed speed (constraint-aware value)."""
    def _cell(k):
        m = summary[(np.isclose(summary["kappa_h_max"], k))
                    & (np.isclose(summary["u_target"], u_target))]
        return {
            "kappa": float(k),
            "sup_e_perp_mean": float(m["sup_e_perp"].mean()),
            "fail_rate": float((m["status"] != "ok").mean()),
            "n": int(len(m)),
        }
    feas, infeas = _cell(kappa_feasible), _cell(kappa_infeasible)
    return {
        "u_target": u_target,
        "feasible": feas,
        "infeasible": infeas,
        "value_gap_sup": infeas["sup_e_perp_mean"] / max(feas["sup_e_perp_mean"], 1e-9),
        "constraint_aware_value": (feas["fail_rate"] < 0.5 <= infeas["fail_rate"]
                                   or feas["sup_e_perp_mean"] < infeas["sup_e_perp_mean"]),
    }


def app2_success_sigmoid(summary) -> Dict[str, Any]:
    """② P_succ(κ)=1−ρ_fail(κ) sigmoid vs the closed-form C1 wall κ_max(u).

    κ_max(u) from the shared PhiAUV closed form (accompanying paper, Sec. 3.1);
    the Gumbel 50%-cross anchor is the closed-form GUMBEL_HALF_CROSS_DELTA3.
    """
    try:
        from sim_python.models.phi_auv import PhiAUV  # shared closed form (scipy-gated)
        phi = PhiAUV()
        kappa_max = phi.kappa_max
    except Exception:  # pragma: no cover - scipy absent locally
        kappa_max = None

    out = {"per_u": [], "gumbel_half_cross_delta3": GUMBEL_HALF_CROSS_DELTA3}
    for u in sorted(np.unique(summary["u_target"])):
        sub = summary[np.isclose(summary["u_target"], u)]
        ks = np.array(sorted(np.unique(sub["kappa_h_max"])))
        psucc = np.array([1.0 - (sub[np.isclose(sub["kappa_h_max"], k)]["status"] != "ok").mean()
                          for k in ks])
        # empirical κ at P_succ=0.5 (linear interp on the descending curve)
        k50 = float("nan")
        for i in range(len(ks) - 1):
            if (psucc[i] - 0.5) * (psucc[i + 1] - 0.5) <= 0 and psucc[i] != psucc[i + 1]:
                f = (0.5 - psucc[i]) / (psucc[i + 1] - psucc[i])
                k50 = float(ks[i] + f * (ks[i + 1] - ks[i]))
                break
        kmax = float(kappa_max(float(u))) if kappa_max is not None else float("nan")
        out["per_u"].append({
            "u_target": float(u), "kappa": ks.tolist(), "P_succ": psucc.tolist(),
            "kappa50_emp": k50, "kappa_max_closed_form": kmax,
            "sigmoid_monotone_decreasing": bool(np.all(np.diff(psucc) <= 1e-9)),
        })
    return out


def app3_corridor_containment(
    summary, *, corridor_halfwidth: float = 5.0, kappa_feasible: float = 0.10,
) -> Dict[str, Any]:
    """③ Corridor: feasible cells stay within half-width ε(C) → no collision.

    Default half-width 5.0 m = the collision threshold (|e_⊥|>5 m sets
    collision_flag); all feasible tracking cells had collision_flag=0, so they
    are contained. (A tighter corridor, e.g. 1.5 m, additionally exposes the
    u=0.8 slow-speed stall scatter — reported via `contained_fraction`.)
    """
    feas = summary[(summary["kappa_h_max"] <= kappa_feasible)
                   & (summary["status"] == "ok")]
    sup = feas["sup_e_perp"].to_numpy(dtype=float) if len(feas) else np.array([])
    return {
        "corridor_halfwidth": corridor_halfwidth,
        "kappa_feasible_max": kappa_feasible,
        "n_feasible_cells": int(len(feas)),
        "max_sup_e_perp": float(sup.max()) if sup.size else float("nan"),
        "contained_fraction": float((sup < corridor_halfwidth).mean()) if sup.size else float("nan"),
        "no_collision": bool(sup.size and (sup < corridor_halfwidth).all()),
    }


if __name__ == "__main__":  # pure-arithmetic self-test (no holoocean / no parquet)
    try:
        import pandas as pd  # noqa: local self-test only
    except ModuleNotFoundError:
        print("app_analysis self-test SKIP (pandas absent in base env; runs in sci).")
        raise SystemExit(0)

    print("app_analysis self-test (synthetic; no holoocean) ...")
    rows = []
    rng = np.random.default_rng(0)
    for k in [0.06, 0.10, 0.14, 0.18, 0.22, 0.27]:
        for u in [0.8, 1.5]:
            for s in range(5):
                fail = rng.random() < min(0.95, max(0.0, (k - 0.06) / 0.21))
                rows.append({"kappa_h_max": k, "u_target": u, "seed": s,
                             "sup_e_perp": 0.3 + 30 * k * (2.0 if fail else 1.0),
                             "status": "lost" if fail else "ok"})
    df = pd.DataFrame(rows)
    a1 = app1_constraint_value(df)
    a2 = app2_success_sigmoid(df)
    a3 = app3_corridor_containment(df)
    assert a1["value_gap_sup"] > 1.0, a1
    # Success sigmoid: overall trend decreasing (finite-seed scatter may break
    # strict per-step monotonicity — assert the endpoints, not every step).
    assert all(p["P_succ"][0] >= p["P_succ"][-1] for p in a2["per_u"]), a2
    assert abs(GUMBEL_HALF_CROSS_DELTA3 - 0.36651) < 1e-4
    assert 0.0 <= a3["contained_fraction"] <= 1.0
    print(f"  ① value_gap={a1['value_gap_sup']:.2f}  ② δ₃_anchor={GUMBEL_HALF_CROSS_DELTA3:.5f}"
          f"  ③ contained={a3['contained_fraction']:.2f}  OK")
    print("app_analysis self-test PASS.")
