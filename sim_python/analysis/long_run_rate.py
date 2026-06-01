"""
sim_python.analysis.long_run_rate — long-run failure-rate analysis helpers.

Helpers (accompanying paper, Sec. 3.7):
- compute_rho_fail(df) → per-cell aggregation
- bound_rho_fail(delta_onset, Delta_s_min) → theoretical upper bound
- variance_decay_rate(df, axis_col, value_col) → (slope, intercept, R²) log-log fit
- bernoulli_degeneration(k, alpha=0.5) → analytic ln((1+e^k)/2) [Touchette §IV Ex9]
- renewal_three_step(df, expected_E_Delta_s, expected_delta_onset) → 3-step SLLN check

Cite
----
Accompanying paper, Sec. 3.7 (infinite-horizon renewal long-run rate).
"""

import math
import numpy as np
import pandas as pd
from scipy.stats import linregress


def bernoulli_degeneration(k: float, alpha: float = 0.5) -> float:
    """Touchette §IV Example 9 Bernoulli α=1/2 case:
    λ(k) = ln((1 + e^k) / 2)

    For α=0.5, this is the analytic CGF (cumulant generating function).
    Used as an independently verified analytic anchor.

    Cite: accompanying paper, Sec. 3.7; Touchette §IV Ex9.
    """
    if alpha != 0.5:
        # General case: λ(k) = ln(α·e^k + (1−α))
        return float(math.log(alpha * math.exp(k) + (1.0 - alpha)))
    return float(math.log((1.0 + math.exp(k)) / 2.0))


def bound_rho_fail(delta_onset: float, Delta_s_min: float) -> float:
    """Theoretical upper bound (accompanying paper, Sec. 3.7):
    ρ_fail ≤ δ_onset / Δs_min a.s.
    """
    if Delta_s_min <= 0:
        return float("inf")
    return float(delta_onset) / float(Delta_s_min)


def compute_rho_fail(df: pd.DataFrame, axis_cols=("n_onsets_target",)) -> pd.DataFrame:
    """Aggregate ρ_fail by axis_cols (typically n_onsets_target).

    Returns DataFrame with columns:
      [axis_cols, n_seeds, mean_rho_fail, std_rho_fail, var_rho_fail,
       ci_lo_95, ci_hi_95, L_actual_mean]
    """
    valid = df[df.status.isin(["ok"])].copy()
    if len(valid) == 0:
        return pd.DataFrame()
    rows = []
    for keys, group in valid.groupby(list(axis_cols)):
        if not isinstance(keys, tuple):
            keys = (keys,)
        n = len(group)
        m = float(group.rho_fail.mean())
        s = float(group.rho_fail.std())
        v = float(group.rho_fail.var())
        se = s / max(math.sqrt(n), 1.0)
        ci_lo = m - 1.96 * se
        ci_hi = m + 1.96 * se
        L_mean = float(group.L_actual.mean()) if "L_actual" in group.columns else float("nan")
        row = {k: v_ for k, v_ in zip(axis_cols, keys)}
        row.update({
            "n_seeds": int(n), "mean_rho_fail": m, "std_rho_fail": s,
            "var_rho_fail": v, "ci_lo_95": ci_lo, "ci_hi_95": ci_hi,
            "L_actual_mean": L_mean,
        })
        rows.append(row)
    return pd.DataFrame(rows)


def variance_decay_rate(agg_df: pd.DataFrame, axis_col: str = "L_actual_mean", value_col: str = "var_rho_fail") -> dict:
    """Fit log-log var vs L slope.
    target slope ∈ [-1.3, -0.7] (ideal -1 for var ∝ 1/L).

    Returns: {slope, intercept, R², n_points, passed_strict, passed_loose}
    """
    if len(agg_df) < 3:
        return {"slope": float("nan"), "intercept": float("nan"), "R2": float("nan"),
                "n_points": len(agg_df), "passed_strict": False, "passed_loose": False}
    valid = agg_df[(agg_df[axis_col] > 0) & (agg_df[value_col] > 0)].copy()
    if len(valid) < 3:
        return {"slope": float("nan"), "intercept": float("nan"), "R2": float("nan"),
                "n_points": len(valid), "passed_strict": False, "passed_loose": False}
    log_x = np.log(valid[axis_col].values)
    log_y = np.log(valid[value_col].values)
    res = linregress(log_x, log_y)
    slope = float(res.slope)
    return {
        "slope": slope, "intercept": float(res.intercept), "R2": float(res.rvalue ** 2),
        "n_points": int(len(valid)),
        "passed_strict": bool(-1.3 <= slope <= -0.7),
        "passed_loose": bool(-1.5 <= slope <= -0.5),
    }


def renewal_three_step(df: pd.DataFrame, expected_E_Delta_s: float, expected_delta_onset: float) -> dict:
    """Verify the 3-step Kolmogorov SLLN chain (accompanying paper, Sec. 3.7).

    (i) N(L)/L → 1/E[Δs_1]: empirical N/L vs analytic 1/E[Δs]
    (ii) (1/N)·ΣX_i → δ_onset: empirical ΣX/N vs δ_onset
    (iii) composite: ρ_fail → δ_onset/E[Δs]

    Each Δ < 20% PASS.
    """
    valid = df[df.status == "ok"].copy()
    if len(valid) == 0:
        return {"step_i": {}, "step_ii": {}, "step_iii": {}, "all_pass": False}

    # Step (i): N(L)/L should → 1/E[Δs]
    N_per_L_emp = (valid.n_onsets_actual / valid.L_actual).mean()
    N_per_L_theory = 1.0 / max(expected_E_Delta_s, 1e-9)
    delta_i = abs(N_per_L_emp - N_per_L_theory) / max(N_per_L_theory, 1e-9)

    # Step (ii): ΣX/N should → δ_onset
    if "S_L" in valid.columns and "n_onsets_actual" in valid.columns:
        X_per_N_emp = (valid.S_L / valid.n_onsets_actual.replace(0, 1)).mean()
    else:
        X_per_N_emp = float("nan")
    delta_ii = abs(X_per_N_emp - expected_delta_onset) / max(expected_delta_onset, 1e-9)

    # Step (iii): ρ_fail → δ_onset/E[Δs]
    rho_emp = valid.rho_fail.mean()
    rho_theory = expected_delta_onset / max(expected_E_Delta_s, 1e-9)
    delta_iii = abs(rho_emp - rho_theory) / max(rho_theory, 1e-9)

    return {
        "step_i": {"emp": float(N_per_L_emp), "theory": float(N_per_L_theory), "delta": float(delta_i),
                   "pass": bool(delta_i < 0.20)},
        "step_ii": {"emp": float(X_per_N_emp), "theory": float(expected_delta_onset), "delta": float(delta_ii),
                    "pass": bool(delta_ii < 0.20)},
        "step_iii": {"emp": float(rho_emp), "theory": float(rho_theory), "delta": float(delta_iii),
                     "pass": bool(delta_iii < 0.20)},
        "all_pass": bool(delta_i < 0.20 and delta_ii < 0.20 and delta_iii < 0.20),
    }


if __name__ == "__main__":
    import sys

    # Smoke 1: bernoulli_degeneration analytic check
    val = bernoulli_degeneration(0.5, alpha=0.5)
    expected = math.log((1.0 + math.exp(0.5)) / 2.0)
    diff = abs(val - expected)
    print(f"smoke 1 (Bernoulli α=0.5, k=0.5): λ = {val:.7f}, expected {expected:.7f}, Δ={diff:.2e}")
    assert diff < 1e-12, f"bernoulli_degeneration analytic mismatch"
    # λ(0.5) = ln((1+e^0.5)/2) = ln(1.3243606...) = 0.28092980362016...
    # The closed form ln((1+e^k)/2) evaluated at k=0.5 is 0.28092980.
    assert abs(val - 0.28092980362016146) < 1e-10, f"λ(0.5) = {val}, expected ≈ 0.28092980"
    sys.stdout.flush()

    # Smoke 2: bound_rho_fail sanity
    bd = bound_rho_fail(delta_onset=0.01, Delta_s_min=0.5)
    print(f"smoke 2: bound_rho_fail(0.01, 0.5) = {bd:.4f} (expected 0.02)")
    assert abs(bd - 0.02) < 1e-9
    sys.stdout.flush()

    # Smoke 3: variance_decay synthetic Bernoulli
    rng = np.random.Generator(np.random.PCG64(42))
    N_levels = [50, 100, 200, 500, 1000]
    n_seeds = 200
    p_fail = 0.05  # synthetic per-onset failure prob
    rows = []
    for N in N_levels:
        for s in range(n_seeds):
            X_seq = rng.binomial(1, p_fail, size=N)
            Delta_s_seq = rng.uniform(0.4, 0.8, size=N)
            L = float(Delta_s_seq.sum())
            S_L = int(X_seq.sum())
            rows.append({"n_onsets_target": N, "status": "ok",
                         "L_actual": L, "S_L": S_L, "n_onsets_actual": N,
                         "rho_fail": S_L / max(L, 1e-9)})
    df_syn = pd.DataFrame(rows)
    agg = compute_rho_fail(df_syn, axis_cols=("n_onsets_target",))
    print(f"smoke 3 aggregated:")
    print(agg[['n_onsets_target', 'mean_rho_fail', 'var_rho_fail', 'L_actual_mean']].to_string(index=False))
    var_fit = variance_decay_rate(agg, axis_col="L_actual_mean", value_col="var_rho_fail")
    print(f"  variance decay slope = {var_fit['slope']:.3f}, R² = {var_fit['R2']:.3f}")
    print(f"  passed_strict [-1.3, -0.7]: {var_fit['passed_strict']}")
    assert var_fit['passed_strict'], f"synthetic Bernoulli should give slope ≈ -1, got {var_fit['slope']}"
    sys.stdout.flush()

    # Smoke 4: renewal_three_step synthetic
    chain = renewal_three_step(df_syn, expected_E_Delta_s=0.6, expected_delta_onset=p_fail)
    print(f"smoke 4 renewal 3-step:")
    print(f"  (i) N/L: emp={chain['step_i']['emp']:.4f} vs theory={chain['step_i']['theory']:.4f} Δ={chain['step_i']['delta']:.3f} pass={chain['step_i']['pass']}")
    print(f"  (ii) ΣX/N: emp={chain['step_ii']['emp']:.4f} vs theory={chain['step_ii']['theory']:.4f} Δ={chain['step_ii']['delta']:.3f} pass={chain['step_ii']['pass']}")
    print(f"  (iii) ρ_fail: emp={chain['step_iii']['emp']:.4f} vs theory={chain['step_iii']['theory']:.4f} Δ={chain['step_iii']['delta']:.3f} pass={chain['step_iii']['pass']}")
    assert chain['all_pass'], "synthetic 3-step should all PASS"
    sys.stdout.flush()

    # Smoke 5: bernoulli range sanity
    for k in [-1.0, 0.0, 0.5, 1.0, 2.0]:
        v = bernoulli_degeneration(k, alpha=0.5)
        print(f"smoke 5: λ({k}) = {v:.5f}")
    sys.stdout.flush()

    print("\n--- long_run_rate smokes PASS ---")
    sys.stdout.flush()
