"""ε three-decomposition (accompanying paper, Sec. 4.2).

Implements the post-hoc empirical split of arc-window cross-track error into
three theory-anchored components:

    sup_e_perp_arc  ≈  ε_track  +  ε_trans  +  ε_cover  +  residual

following the orthogonality argument of the accompanying paper.  Each
component traces to a distinct failure mechanism and a distinct theory chain:

- **ε_track** (steady-state ISS band): 95-th percentile of |e_⊥| over
  far-from-onset segments (after ≥5·s95 settling, before next onset's s95
  lead-in).  Matches the steady-state anchor ≈ 0.04 m at ω·T_r ≤ 0.3.
- **ε_trans** (geometric overshoot o_κ + bandwidth s95): max |e_⊥| over
  per-onset zones ``[s_i, s_i + s95]``; reduce across onsets by max
  (worst-onset transient, per the no-accumulation sup-over-onsets framing).
  Closed form ``o_κ·R_min/(1+o_κ)`` at the anchor (RPM=700, u=1.5) gives
  ≈ 2.33 m.
- **ε_cover** (sampling-coverage, Gumbel): residual after ε_track + ε_trans
  subtracted, capped at the ncx²_2 closed-form dimensionless bound on
  per-onset coverage failure (accompanying paper, Sec. 3.3).

The ``residual`` field reports the leftover after all three are accounted
for; |residual|/sup_e_perp_arc ≤ 5% on ≥80% of valid rows is the
orthogonality gate.

Theory cites
------------
- Accompanying paper, Sec. 4.2 (three-decomposition + orthogonality).
- Accompanying paper, Sec. 3.1 (R_min, o_κ).
- Accompanying paper, Sec. 3.3 (Gumbel, ε_cover form).
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Closed-form helpers (theory anchors)
# ---------------------------------------------------------------------------


def epsilon_trans_closed_form(o_kappa: float, R_min: float) -> float:
    """ε_trans closed-form (accompanying paper, Sec. 3.1 + Sec. 4.2).

    ``ε_trans = o_κ · R_min / (1 + o_κ)`` — deterministic inscribed offset
    from transient peak curvature R_peak = R_min/(1+o_κ).  At the anchor
    (RPM ≈ 700, u ≈ 1.5): ``o_κ = 0.524``, ``R_min(1.5) ≈ 6.81 m`` ⇒
    ``ε_trans ≈ 2.33 m``.

    Args:
        o_kappa: dimensionless transient overshoot ratio (peak/steady).
        R_min: minimum turning radius (m) at the working surge speed u_lo.

    Returns:
        ε_trans (m).
    """
    return float(o_kappa) * float(R_min) / (1.0 + float(o_kappa))


def epsilon_cover_bound(
    D2: float,
    ball_radius_sq: float = 1.0,
    K_samples: int = 50,
) -> float:
    """ε_cover dimensionless bound (accompanying paper, Sec. 3.3).

    Per-rollout coverage probability is ``P_one = F_{χ²_2(2D²)}(2·r²)``
    (non-central chi-squared df=2, ncp=2·D²) and the worst-case per-onset
    coverage-failure probability under K independent rollouts is
    ``δ_onset = (1 − P_one)^K``.  We return ``min(δ_onset, 1.0)`` as the
    dimensionless (ratio-of-R_min) cap on ε_cover; the caller multiplies by
    ``R_min(u)`` (or by ε_kin = R_min/(1+o_κ) for the tighter Gumbel form).

    Args:
        D2: per-onset Mahalanobis squared distance ½‖δu*‖²_{Σ⁻¹}.
        ball_radius_sq: r² target for the unit-ball coverage event
            (default r²=1).
        K_samples: MPPI rollout count (anchor K=50).

    Returns:
        ε_cover bound (dimensionless ratio of R_min, in [0, 1]).
    """
    from scipy.stats import ncx2

    p_one = ncx2.cdf(2.0 * float(ball_radius_sq), df=2, nc=2.0 * float(D2))
    # K independent rollouts → success if any hits; failure = miss all K.
    delta_onset = float((1.0 - p_one) ** int(K_samples))
    return float(min(max(delta_onset, 0.0), 1.0))


# ---------------------------------------------------------------------------
# ε three-decomposition
# ---------------------------------------------------------------------------


def _arc_mask(s: np.ndarray, s_lo: float, s_hi: float) -> np.ndarray:
    """Boolean mask: arc-length sample falls within ``[s_lo, s_hi]``."""
    return (s >= s_lo) & (s <= s_hi)


def decompose_epsilon(
    e_perp_trajectory: np.ndarray,
    s_trajectory: np.ndarray,
    onset_s_starts: Sequence[float],
    s95: float,
    phi_auv,
    u_target: float,
    kappa_per_onset: float,
    ball_radius_sq: float = 1.0,
    K_samples: int = 50,
    D2: float | None = None,
    Sigma_diag_base_var: float = 0.05,
    Sigma_scale: float = 1.0,
) -> Dict[str, float]:
    """ε three-decomposition (accompanying paper, Sec. 4.2).

    Windowing rules:

    - **arc segment**: ``[s_arc_start, s_arc_end]`` where
      ``s_arc_start = onset_s_starts[0]`` (first onset begin) and
      ``s_arc_end = s_trajectory[-1]``.  All sup/percentile reductions are
      done **inside this arc window** to avoid lead-in contamination.
    - **ε_trans (worst-onset transient)**: for each onset i compute
      ``peak_i = max |e_⊥|`` over ``s ∈ [s_i, s_i + s95]``; reduce across
      onsets by **max** (per the no-accumulation sup framing).
    - **ε_track (steady-state band)**: far-from-onset segments
      ``[s_i + 5·s95, s_{i+1} − s95]`` (and the tail
      ``[s_{N-1} + 5·s95, s_arc_end]``).  For each non-empty segment take
      the 95-th percentile of ``|e_⊥|``; reduce across segments by **median**.
    - **ε_cover**: ``max(0, sup_e_perp_arc − ε_track − ε_trans)`` capped at
      ``epsilon_cover_bound(D², r², K) · R_min(u_target)``.
    - **residual**: ``sup_e_perp_arc − (ε_track + ε_trans + ε_cover)``.
      |residual|/sup_e_perp_arc ≤ 5% is the P1 orthogonality gate.

    Args:
        e_perp_trajectory: shape (T,) per-timestep cross-track error (m).
        s_trajectory: shape (T,) arc-length along path per timestep (m).
        onset_s_starts: list of arc-length s_i at each onset i = 1..N.
        s95: bandwidth s95 closed-form for the working u_target (m).
        phi_auv: Φ_AUV object exposing ``R_min(u) -> float`` (m).
        u_target: working surge speed (m/s) for R_min lookup.
        kappa_per_onset: scenario κ_per_onset (1/m); used to derive D² if not
            supplied directly.
        ball_radius_sq: r² for ε_cover ncx²_2 closed-form (default 1.0,
            unit-ball anchor).
        K_samples: MPPI rollout count for ε_cover bound (default 50).
        D2: per-onset ½‖δu*‖²_{Σ⁻¹} override.  When None, derived as
            ``D² = 0.5 · (κ_per_onset · u_target)² / σ²_r`` with
            ``σ²_r = Sigma_diag_base_var · Sigma_scale`` (C3 closed-form for
            a single onset).
        Sigma_diag_base_var: nominal Σ_diag_base entry (default 0.05).
        Sigma_scale: nominal Σ_scale multiplier (default 1.0 ⇒ var
            0.05 · 1.0 = 0.05; plateau region).

    Returns:
        dict with keys:
            - ``eps_track`` (float, m): steady-state 95-th percentile band.
            - ``eps_trans`` (float, m): worst-onset transient peak.
            - ``eps_cover`` (float, m): leftover capped by ncx²_2 bound.
            - ``residual`` (float, m): sup_arc − sum (positive ⇒ under-decomp).
            - ``sup_e_perp_arc`` (float, m): max |e_⊥| over arc window.
            - ``n_far_from_onset_segments`` (int): audit count of non-empty
              far-from-onset segments contributing to ε_track median.
            - ``D2_used`` (float): D² used by ε_cover bound (for audit).
            - ``eps_cover_bd_raw`` (float, m): pre-cap ncx²_2 × R_min cap value.

    Edge cases:
        - empty ``onset_s_starts`` ⇒ ε_trans = 0, ε_track = 95-th pctl of
          full trajectory, ε_cover = 0, residual = 0.

    Cite
    ----
    Accompanying paper, Sec. 4.2 (three-decomposition + orthogonality);
    Sec. 3.3 (sampling-coverage); Sec. 3.1 (R_min, o_κ).
    """
    e_perp = np.asarray(e_perp_trajectory, dtype=np.float64)
    s = np.asarray(s_trajectory, dtype=np.float64)
    if e_perp.shape != s.shape:
        raise ValueError(
            f"shape mismatch: e_perp {e_perp.shape} vs s {s.shape}"
        )
    abs_e = np.abs(e_perp)
    onsets = [float(x) for x in onset_s_starts]
    N = len(onsets)

    # --- Edge case: no onsets ------------------------------------------------
    if N == 0:
        sup_full = float(abs_e.max()) if abs_e.size > 0 else 0.0
        eps_track = float(np.percentile(abs_e, 95)) if abs_e.size > 0 else 0.0
        return {
            "eps_track": eps_track,
            "eps_trans": 0.0,
            "eps_cover": 0.0,
            "residual": sup_full - eps_track,
            "sup_e_perp_arc": sup_full,
            "n_far_from_onset_segments": 0,
            "D2_used": 0.0,
            "eps_cover_bd_raw": 0.0,
        }

    # --- Arc window ---------------------------------------------------------
    s_arc_start = onsets[0]
    s_arc_end = float(s[-1]) if s.size > 0 else s_arc_start
    arc_mask = _arc_mask(s, s_arc_start, s_arc_end)
    if not arc_mask.any():
        # No samples in arc window — defensive return.
        return {
            "eps_track": 0.0,
            "eps_trans": 0.0,
            "eps_cover": 0.0,
            "residual": 0.0,
            "sup_e_perp_arc": 0.0,
            "n_far_from_onset_segments": 0,
            "D2_used": 0.0,
            "eps_cover_bd_raw": 0.0,
        }
    sup_e_perp_arc = float(abs_e[arc_mask].max())

    # --- ε_trans: max peak in [s_i, s_i + s95], reduced by max over onsets --
    per_onset_peaks: List[float] = []
    for s_i in onsets:
        zone_mask = _arc_mask(s, s_i, s_i + float(s95))
        if zone_mask.any():
            per_onset_peaks.append(float(abs_e[zone_mask].max()))
    eps_trans = float(max(per_onset_peaks)) if per_onset_peaks else 0.0

    # --- ε_track: 95-th pctl of |e_⊥| over far-from-onset segments ----------
    # Segment between onset i and onset i+1: [s_i + 5·s95, s_{i+1} − s95].
    # Tail segment after last onset: [s_{N-1} + 5·s95, s_arc_end].
    five_s95 = 5.0 * float(s95)
    one_s95 = float(s95)
    seg_p95: List[float] = []
    n_segments = 0
    for i in range(N - 1):
        lo = onsets[i] + five_s95
        hi = onsets[i + 1] - one_s95
        if hi > lo:
            mask = _arc_mask(s, lo, hi)
            if mask.any():
                seg_p95.append(float(np.percentile(abs_e[mask], 95)))
                n_segments += 1
    # Tail after last onset
    lo_tail = onsets[-1] + five_s95
    if s_arc_end > lo_tail:
        mask = _arc_mask(s, lo_tail, s_arc_end)
        if mask.any():
            seg_p95.append(float(np.percentile(abs_e[mask], 95)))
            n_segments += 1
    eps_track = float(np.median(seg_p95)) if seg_p95 else 0.0

    # --- ε_cover: capped remainder ------------------------------------------
    raw_remainder = sup_e_perp_arc - eps_track - eps_trans
    R_min_target = float(phi_auv.R_min(float(u_target)))
    if D2 is None:
        sigma_r_sq = float(Sigma_diag_base_var) * float(Sigma_scale)
        # Guard: avoid divide-by-zero; sigma_r_sq=0 ⇒ infinite D² ⇒ perfect cover.
        if sigma_r_sq <= 0.0:
            D2_val = float("inf")
        else:
            D2_val = 0.5 * (float(kappa_per_onset) * float(u_target)) ** 2 / sigma_r_sq
    else:
        D2_val = float(D2)
    cover_bd_dimless = epsilon_cover_bound(
        D2_val, ball_radius_sq=ball_radius_sq, K_samples=K_samples
    )
    eps_cover_bd_raw = cover_bd_dimless * R_min_target
    eps_cover = float(max(0.0, min(raw_remainder, eps_cover_bd_raw)))

    residual = sup_e_perp_arc - (eps_track + eps_trans + eps_cover)

    return {
        "eps_track": eps_track,
        "eps_trans": eps_trans,
        "eps_cover": eps_cover,
        "residual": float(residual),
        "sup_e_perp_arc": sup_e_perp_arc,
        "n_far_from_onset_segments": int(n_segments),
        "D2_used": float(D2_val) if np.isfinite(D2_val) else float("inf"),
        "eps_cover_bd_raw": float(eps_cover_bd_raw),
    }


# ---------------------------------------------------------------------------
# __main__ smoke tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Smoke 1: synthetic anchor case (1 onset, transient peak ≈ 1.5 m,
    # tracking noise 0.04 m).  Expect eps_trans > 1.0, eps_track < 0.20,
    # residual small (orthogonal decomposition).
    n_samples = 1000
    s = np.linspace(0.0, 30.0, n_samples)
    e_perp = np.zeros_like(s)
    onset_mask = (s >= 5.0) & (s <= 9.5)
    e_perp[onset_mask] = 1.5 * np.exp(-((s[onset_mask] - 5.5) ** 2) / 0.5)
    # tracking noise 0.04 m baseline (steady-state band, T-B ISS regime)
    e_perp += 0.04 * np.random.RandomState(42).randn(n_samples)

    class MockPhiAUV:
        def R_min(self, u):
            return 6.81 if abs(u - 1.5) < 0.1 else 5.0

        def o_kappa(self, u):
            return 0.52

    result = decompose_epsilon(
        e_perp_trajectory=e_perp,
        s_trajectory=s,
        onset_s_starts=[5.0],
        s95=4.5,
        phi_auv=MockPhiAUV(),
        u_target=1.5,
        kappa_per_onset=0.10,
        ball_radius_sq=1.0,
    )
    print(f"smoke 1 (anchor case):")
    for k, v in result.items():
        print(f"  {k:30s} = {v}")
    assert result["eps_trans"] > 1.0, (
        f"smoke 1 FAIL: peak overshoot eps_trans={result['eps_trans']:.3f} < 1.0"
    )
    assert result["eps_track"] < 0.20, (
        f"smoke 1 FAIL: noise-only steady-state eps_track={result['eps_track']:.3f} >= 0.20"
    )
    assert abs(result["residual"]) < 0.5, (
        f"smoke 1 FAIL: residual={result['residual']:.3f}, expected |.| < 0.5"
    )
    print("smoke 1 PASS")

    # Smoke 2: ε_trans closed-form anchor (RPM=700, u=1.5)
    eps_trans_anchor = epsilon_trans_closed_form(0.52, 6.81)
    print(
        f"\nsmoke 2 (closed-form anchor):\n"
        f"  epsilon_trans_closed_form(o_κ=0.52, R_min=6.81) = {eps_trans_anchor:.4f}"
    )
    assert abs(eps_trans_anchor - 2.33) < 0.05, (
        f"smoke 2 FAIL: closed-form ε_trans = {eps_trans_anchor:.3f}, expected 2.33"
    )
    print("smoke 2 PASS")

    # Smoke 3: ε_cover bound monotonicity in D²
    bd_low = epsilon_cover_bound(D2=0.5, ball_radius_sq=1.0, K_samples=50)
    bd_high = epsilon_cover_bound(D2=5.0, ball_radius_sq=1.0, K_samples=50)
    print(
        f"\nsmoke 3 (ε_cover bound):\n"
        f"  epsilon_cover_bound(D²=0.5, r²=1, K=50) = {bd_low:.6f}\n"
        f"  epsilon_cover_bound(D²=5.0, r²=1, K=50) = {bd_high:.6f}"
    )
    assert bd_low < 0.5, (
        f"smoke 3 FAIL: low D² should give small ε_cover bound, got {bd_low}"
    )
    assert bd_high >= bd_low, (
        f"smoke 3 FAIL: high D² should give bigger ε_cover bound, "
        f"got {bd_high} vs {bd_low}"
    )
    print("smoke 3 PASS")

    print("\n--- epsilon_decomposition smokes PASS ---")
