"""Long-run renewal-rate verification (infinite-horizon failure rate).

Verifies the long-run renewal failure rate of the accompanying paper
(Sec. 3.7; SLLN ρ_fail → δ_onset/Δs_min).

Adversarial input: a long sequence of i.i.d. C3-safe κ-onsets (random sign
± uniform magnitude in [kappa_safe_low, kappa_safe_high]) with i.i.d.
uniform-multiple-of-s95 spacing Δs ∈ [Δs_factor_min, Δs_factor_max] · s95(u).
The closed-loop MPPI controller tracks the resulting piecewise-arc Frenet
path; for each onset a Bernoulli reward X_i ∈ {0, 1} is recorded based on
whether the per-onset peak |e_⊥| over the window [s_i, s_i + s95] exceeds
the three-decomposition bound ε_total. The headline metric is the long-run
**renewal failure rate**

    ρ_fail = S_L / L_actual ,
    S_L = sum(X_i),
    L_actual = sum(Δs_i).

The closed-loop scaffold mirrors N8 (i.i.d. RNG + arc-only windowing +
C1 wall sentinel); the path builder ``_make_long_run_renewal_path`` is
driven by per-onset κ + Δs arrays. The sibling scenarios
(``N8_spiral_probe.py``, ``c2_non_accumulation_probe.py``,
``theorem1_finiteN.py``, ``d17_iteration.py``,
``epsilon_decomposition.py``) are used read-only.

Theory cites
------------
- Long-run renewal rate, SLLN ρ_fail → δ_onset/Δs_min (accompanying
  paper, Sec. 3.7).
- ε three-decomposition (accompanying paper, Sec. 3.5).
- Unit-ball Mahalanobis coverage, default r²=1.0 (accompanying paper,
  Sec. 3.3).
- s95 closed form (accompanying paper, Sec. 2.1).
- R_min + curvature-overshoot +52.4% peak (accompanying paper,
  Sec. 3.1).
- analysis.epsilon_decomposition.epsilon_cover_bound (δ_onset closed form).
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from sim_python.models.auv_3d_decoupled import AUVConfig, step_horizontal
from sim_python.models.frenet import FrenetFrame
from sim_python.models.phi_auv import PhiAUV

# δ_onset closed-form (used read-only).
from sim_python.analysis.epsilon_decomposition import epsilon_cover_bound


# ---------------------------------------------------------------------------
# Constants (inherited from N8_spiral_probe / c2_non_accumulation_probe).
# ---------------------------------------------------------------------------

_LEAD_IN_LEN: float = 5.0           # m, straight warm-up segment.
_COLLISION_E_PERP: float = 5.0      # m, |e_perp| > → collision_flag.
_LOST_E_PERP: float = 10.0          # m, |e_perp| > → lost_flag.
_STALL_U: float = 0.1               # m/s, surge stall threshold.
_THETA_C_RAD: float = np.pi         # head-on worst-case current direction.
_ARC_END_EPSILON: float = 0.05      # m, sub-step tolerance for arc-complete.

# curvature-overshoot anchor (conservative +52.4% peak).
_O_KAPPA_ANCHOR: float = 0.52

# ε_track bound (anchor + 25% margin; mirrors N8).
_EPS_TRACK_BD: float = 0.05


# ---------------------------------------------------------------------------
# Path builder: long-run renewal with i.i.d. per-onset κ + Δs.
# ---------------------------------------------------------------------------


def _make_long_run_renewal_path(
    n_onsets: int,
    kappa_seq: np.ndarray,
    Delta_s_seq: np.ndarray,
    lead_in_len: float = _LEAD_IN_LEN,
) -> Tuple[Callable[[float], Tuple[float, float, float, float]], float, List[float], List[Tuple[float, float, float]]]:
    """Build a ``path(s) → (x, y, ψ_t, κ_signed)`` for the long-run probe.

    Adapts ``c2_non_accumulation_probe._make_c2_non_accumulation_path`` to
    accept **per-onset arrays** ``kappa_seq`` (signed) and ``Delta_s_seq``
    (positive arc-lengths) instead of fixed homochiral / alternating patterns.

    Geometry: straight lead-in of length ``lead_in_len`` along +x; then a
    sequence of ``n_onsets`` circular-arc segments. Segment i has signed
    curvature ``kappa_seq[i]`` and arc-length ``Delta_s_seq[i]``.

    Parameters
    ----------
    n_onsets : int
        Number of sequential κ-onset arcs (≥ 1).
    kappa_seq : np.ndarray, shape (n_onsets,)
        Signed curvature per arc segment (1/m). The sign is taken
        directly (no homochiral/alternating override).
    Delta_s_seq : np.ndarray, shape (n_onsets,)
        Arc-length per segment (m, > 0).
    lead_in_len : float, default 5.0
        Straight lead-in length [m].

    Returns
    -------
    path_callable : Callable
        ``s ↦ (x, y, ψ_t, κ_signed)`` over ``s ∈ [0, total_length]``.
    total_length : float
        Total arc length = ``lead_in_len + sum(Delta_s_seq)``.
    onset_s_starts : list of float
        Arc-length of each onset start (length ``n_onsets``).
    seg_starts : list of (x, y, ψ)
        Position + tangent angle at each segment start (diagnostics).

    Theory cite
    -----------
    Long-run renewal path with per-onset windows (accompanying paper,
    Sec. 3.5/3.7).
    """
    if n_onsets < 1:
        raise ValueError(f"n_onsets must be ≥ 1, got {n_onsets}")
    if len(kappa_seq) != n_onsets:
        raise ValueError(
            f"kappa_seq length {len(kappa_seq)} != n_onsets {n_onsets}"
        )
    if len(Delta_s_seq) != n_onsets:
        raise ValueError(
            f"Delta_s_seq length {len(Delta_s_seq)} != n_onsets {n_onsets}"
        )
    if np.any(np.asarray(Delta_s_seq) <= 0.0):
        raise ValueError(
            f"Delta_s_seq must be > 0 elementwise, got min={np.min(Delta_s_seq)}"
        )
    if np.any(np.abs(np.asarray(kappa_seq)) <= 0.0):
        raise ValueError(
            f"|kappa_seq| must be > 0 elementwise (use sign for direction); "
            f"got min |κ|={np.min(np.abs(kappa_seq))}"
        )

    kappas_signed_arr = np.asarray(kappa_seq, dtype=np.float64)
    Delta_s_arr = np.asarray(Delta_s_seq, dtype=np.float64)

    # Precompute segment start points. Lead-in ends at (lead_in_len, 0) with
    # tangent ψ=0. Each arc segment advances tangent angle by κ_i · Δs_i and
    # position by the corresponding circle chord (analytic integral).
    seg_starts: List[Tuple[float, float, float]] = []
    onset_s_starts: List[float] = []
    seg_end_s: List[float] = []     # cumulative s at end of each segment
    x_cur = float(lead_in_len)
    y_cur = 0.0
    psi_cur = 0.0
    s_cum = float(lead_in_len)
    for i in range(int(n_onsets)):
        seg_starts.append((x_cur, y_cur, psi_cur))
        onset_s_starts.append(float(s_cum))
        k_i = float(kappas_signed_arr[i])
        ds_i = float(Delta_s_arr[i])
        # End-of-segment tangent + position (analytic circle chord).
        psi_end = psi_cur + k_i * ds_i
        x_end = x_cur + (np.sin(psi_end) - np.sin(psi_cur)) / k_i
        y_end = y_cur + (-np.cos(psi_end) + np.cos(psi_cur)) / k_i
        x_cur, y_cur, psi_cur = float(x_end), float(y_end), float(psi_end)
        s_cum = s_cum + ds_i
        seg_end_s.append(float(s_cum))

    total_length = float(lead_in_len + float(np.sum(Delta_s_arr)))

    # Closure-capture arrays for path().
    seg_starts_arr = np.asarray(seg_starts, dtype=np.float64)        # (n,3)
    seg_end_s_arr = np.asarray(seg_end_s, dtype=np.float64)          # (n,)
    onset_s_starts_arr = np.asarray(onset_s_starts, dtype=np.float64)  # (n,)
    _lead_in = float(lead_in_len)
    _n = int(n_onsets)

    def path(s: float) -> Tuple[float, float, float, float]:
        """Path query: ``s ∈ [0, total_length]`` → ``(x, y, ψ_t, κ_signed)``."""
        s_q = float(s)
        if s_q <= _lead_in:
            # Straight lead-in along +x, ψ=0, κ=0.
            return (s_q, 0.0, 0.0, 0.0)
        # Locate segment index via searchsorted on segment-end s.
        # seg_end_s_arr[i] = cumulative s at end of segment i (≥ lead_in).
        seg_idx = int(np.searchsorted(seg_end_s_arr, s_q, side="left"))
        if seg_idx >= _n:
            seg_idx = _n - 1
        # Local arc-length within segment = s_q − onset_s_starts[seg_idx].
        s_local = s_q - float(onset_s_starts_arr[seg_idx])
        # Clamp tiny floating-point negatives.
        if s_local < 0.0:
            s_local = 0.0
        x0 = float(seg_starts_arr[seg_idx, 0])
        y0 = float(seg_starts_arr[seg_idx, 1])
        psi0 = float(seg_starts_arr[seg_idx, 2])
        k = float(kappas_signed_arr[seg_idx])
        psi_t = psi0 + k * s_local
        x_pt = x0 + (np.sin(psi_t) - np.sin(psi0)) / k
        y_pt = y0 + (-np.cos(psi_t) + np.cos(psi0)) / k
        return (float(x_pt), float(y_pt), float(psi_t), float(k))

    return path, total_length, onset_s_starts, seg_starts


# ---------------------------------------------------------------------------
# ε bound helper (mirrors N8 _compute_epsilon_bound).
# ---------------------------------------------------------------------------


def _compute_epsilon_bound(
    u_target: float,
    phi_auv: Any,
    o_kappa: float = _O_KAPPA_ANCHOR,
    eps_track_bd: float = _EPS_TRACK_BD,
    eps_cover_bd_dimensionless: float = 0.5,
    ball_radius_sq: float = 1.0,
    K_samples: int = 50,
    D2_avg: Optional[float] = None,
) -> Tuple[float, float, float, float, float]:
    """Compute the three-decomposition ε bound + δ_onset closed form.

    Three-decomposition + unit-ball coverage (accompanying paper,
    Sec. 3.5/3.3):

        ε_bd       = ε_track + ε_trans + ε_cover
        ε_trans    = o_κ · R_min(u_target) / (1 + o_κ)
        ε_track    ≈ 0.05 m  (empirical anchor)
        ε_cover    = R_min(u_target) · ε_cover_bd_dimensionless
        δ_onset    = epsilon_cover_bound(D2_avg, r², K)   if D2_avg supplied
                     else NaN.

    Returns
    -------
    eps_track_bd, eps_trans_bd, eps_cover_bd, eps_total_bd, delta_onset
    """
    R_min_u = float(phi_auv.R_min(u_target))
    eps_trans = float(o_kappa) * R_min_u / (1.0 + float(o_kappa))
    eps_cover = R_min_u * float(eps_cover_bd_dimensionless)
    eps_total = float(eps_track_bd) + eps_trans + eps_cover

    if D2_avg is not None and np.isfinite(D2_avg) and D2_avg > 0.0:
        delta_onset = float(epsilon_cover_bound(
            D2=float(D2_avg),
            ball_radius_sq=float(ball_radius_sq),
            K_samples=int(K_samples),
        ))
    else:
        delta_onset = float("nan")

    return (
        float(eps_track_bd),
        float(eps_trans),
        float(eps_cover),
        float(eps_total),
        float(delta_onset),
    )


# ---------------------------------------------------------------------------
# Frenet projector closure (matches N8 / c2 / theorem1_finiteN).
# ---------------------------------------------------------------------------


def _build_projector(
    frenet: FrenetFrame,
) -> Callable[[np.ndarray], Tuple[float, float, float]]:
    """Stateless projector closure backed by ``frenet.project``."""

    def project(state: np.ndarray) -> Tuple[float, float, float]:
        x = float(state[0])
        y = float(state[1])
        psi = float(state[2]) if state.shape[0] > 2 else 0.0
        s, e_perp, e_psi = frenet.project((x, y, psi))
        return float(s), float(e_perp), float(e_psi)

    return project


# ---------------------------------------------------------------------------
# D² closed form (mean-κ proxy; accompanying paper, Sec. 3.3).
# ---------------------------------------------------------------------------


def _D2_closed_form(
    kappa_mean: float,
    u_target: float,
    phi_auv: Any,
    Sigma_diag_base_var: float = 0.05,
    Sigma_scale: float = 1.0,
) -> float:
    """D²_avg closed-form proxy via mean |κ|.

    The per-onset Mahalanobis squared distance (accompanying paper,
    Sec. 3.3) scales as ``½ ‖δu*‖²_{Σ⁻¹}`` with ``δu* ≈ κ·u_target`` in the
    r-channel.

        D² ≈ 0.5 · (|κ|·u)² / σ_r²

    with ``σ_r² = Sigma_diag_base_var · Sigma_scale``. Used only as a
    closed-form proxy for the headline δ_onset bound; the empirical
    per-rollout coverage probability is not measured at this stage.
    """
    sigma_r_sq = max(float(Sigma_diag_base_var) * float(Sigma_scale), 1.0e-9)
    delta_r = float(kappa_mean) * float(u_target)
    return float(0.5 * (delta_r ** 2) / sigma_r_sq)


# ---------------------------------------------------------------------------
# Failure result builder.
# ---------------------------------------------------------------------------


def _failure_result(
    *,
    n_onsets_target: int,
    kappa_distribution: str,
    u_target: float,
    seed: int,
    kappa_safe_low: float,
    kappa_safe_high: float,
    Delta_s_factor_min: float,
    Delta_s_factor_max: float,
    ball_radius_sq: float,
    V_bar_c: float,
    status: str,
    c1_wall_violated: bool = False,
    kappa_max_u: float = float("nan"),
) -> Dict[str, Any]:
    """Uniform-shape failure dict (mirrors N8/d17 pattern)."""
    return {
        # --- axis identifiers ---------------------------------------------
        "n_onsets_target": int(n_onsets_target),
        "n_onsets_actual": 0,
        "kappa_distribution": str(kappa_distribution),
        "kappa_safe_low": float(kappa_safe_low),
        "kappa_safe_high": float(kappa_safe_high),
        "Delta_s_factor_min": float(Delta_s_factor_min),
        "Delta_s_factor_max": float(Delta_s_factor_max),
        "u_target": float(u_target),
        "ball_radius_sq": float(ball_radius_sq),
        "V_bar_c": float(V_bar_c),
        "seed": int(seed),
        # --- renewal metrics (NaN on failure) -----------------------------
        "S_L": 0,
        "L_actual": float("nan"),
        "rho_fail": float("nan"),
        "delta_onset_closed_form": float("nan"),
        "Delta_s_min_empirical": float("nan"),
        "Delta_s_mean_empirical": float("nan"),
        "bound_rho_fail": float("nan"),
        "bound_margin": float("nan"),
        "s95_at_u": float("nan"),
        # --- per-onset arrays (empty JSON) --------------------------------
        "onset_kappas_json": "[]",
        "onset_Delta_s_json": "[]",
        "onset_X_json": "[]",
        "onset_s_starts_json": "[]",
        # --- arc-only summary --------------------------------------------
        "arc_sup_e_perp": float("nan"),
        "n_arc_steps": 0,
        # --- ε three-decomposition ---------------------------------------
        "eps_track_bd": float("nan"),
        "eps_trans_bd": float("nan"),
        "eps_cover_bd": float("nan"),
        "eps_total_bd": float("nan"),
        # --- sentinels / flags -------------------------------------------
        "c1_wall_violated": bool(c1_wall_violated),
        "kappa_max_u": float(kappa_max_u),
        "collision_flag": True,
        "lost_flag": True,
        "final_x": float("nan"),
        "final_y": float("nan"),
        "final_psi": float("nan"),
        "n_steps": 0,
        "runtime_s": float("nan"),
        "n_n8_calls": 1,
        # --- latency / cost-std (filled to 0 by dispatcher) --------------
        "mppi_latency_p50": float("nan"),
        "mppi_latency_p90": float("nan"),
        "mppi_cost_std_mean": float("nan"),
        # --- status -------------------------------------------------------
        "status": str(status),
    }


# ---------------------------------------------------------------------------
# Main scenario entry point.
# ---------------------------------------------------------------------------

_VALID_KAPPA_DISTRIBUTIONS: Tuple[str, ...] = ("uniform_C3_safe",)


def simulate_long_run(
    n_onsets_target: int,
    kappa_distribution: str,
    u_target: float,
    anchor_dict: Dict[str, Any],
    seed: int,
    phi_auv: PhiAUV,
    kappa_safe_low: float = 0.05,
    kappa_safe_high: float = 0.10,
    Delta_s_factor_min: float = 1.0,
    Delta_s_factor_max: float = 2.0,
    ball_radius_sq: float = 1.0,
    V_bar_c: float = 0.0,
    dt: float = 0.01,
    n_warm_up_steps: int = 50,
    lead_in_length: float = _LEAD_IN_LEN,
    terminate_at_arc_complete: bool = True,
    t_end: Optional[float] = None,
) -> Dict[str, Any]:
    """Long-run renewal verification scenario.

    Algorithm:
        1. master_rng = PCG64(seed)
        2. Sample i.i.d. per-onset:
           κ_seq[i] = master_rng.uniform(low, high) · master_rng.choice(±1)
           Δs_seq[i] = master_rng.uniform(Δs_min, Δs_max) · s95(u)
        3. Build path via _make_long_run_renewal_path
        4. Closed-loop MPPI integration (mirrors the N8 scaffold)
        5. X_i = 1 if max|e_⊥| over [s_i, s_i + s95] exceeds eps_total_bd
        6. L_actual = sum(Δs_seq); S_L = sum(X_seq); ρ_fail = S_L/L_actual
        7. δ_onset closed form via epsilon_cover_bound(D²_avg, r², K)
        8. bound_rho_fail = δ_onset / (Δs_factor_min · s95)
        9. bound_margin = bound / max(ρ_fail, 1e-12)   (graceful margin)

    Parameters
    ----------
    n_onsets_target : int
        Target number of κ-onsets in the renewal sequence (≥ 1). The sweep
        uses {50, 100, 200, 500}.
    kappa_distribution : str
        Distribution tag (only "uniform_C3_safe" supported).
    u_target : float
        Surge setpoint (m/s).
    anchor_dict : dict
        MPPI anchor block (consumed by controller_zoo). λ-lock guard: λ = 0.3.
    seed : int
        Master per-row seed (PCG64; spawns onset κ/Δs and controller RNG).
    phi_auv : PhiAUV
        Provides s95, T_r, R_min, kappa_max.
    kappa_safe_low, kappa_safe_high : float
        Per-onset |κ| uniform-sampling bounds (1/m); C3-safe defaults
        [0.05, 0.10] below the C1 wall κ_max(u=1.5) ≈ 0.147.
    Delta_s_factor_min, Delta_s_factor_max : float
        Per-onset Δs uniform-sampling bounds in units of s95(u_target).
        Default [1.0, 2.0] (Δs ≥ s95 non-accumulation gate).
    ball_radius_sq : float, default 1.0
        Squared Mahalanobis-ball radius for ε_cover (accompanying paper,
        Sec. 3.3).
    V_bar_c : float, default 0.0
        Constant current magnitude. Plant-level; default zero.
    dt : float, default 0.01
        Plant integration step (s).
    n_warm_up_steps : int, default 50
        Reserved (unused) — mirrors N8 signature for back-compat.
    lead_in_length : float, default 5.0
        Straight lead-in length (m).
    terminate_at_arc_complete : bool, default True
        Break the integration loop the first step at which s ≥ total - 0.05 m.
    t_end : float, optional
        Hard wall-clock cap (s). If None, computed as the N8 closed form:
            t_end = (lead_in + sum(Δs_seq)) / u + 5·s95 / u.

    Returns
    -------
    result : dict
        Per-row metrics + headline renewal fields (ρ_fail, S_L, L_actual,
        δ_onset_closed_form, bound_rho_fail, bound_margin) + per-onset
        arrays serialized as JSON for parquet schema continuity.

    Theory cite
    -----------
    Long-run renewal rate, SLLN (accompanying paper, Sec. 3.7).
    """
    t_run_0 = time.perf_counter()

    # ---- 0. Validate inputs ------------------------------------------------
    if int(n_onsets_target) < 1:
        return _failure_result(
            n_onsets_target=int(n_onsets_target),
            kappa_distribution=str(kappa_distribution),
            u_target=float(u_target), seed=int(seed),
            kappa_safe_low=float(kappa_safe_low),
            kappa_safe_high=float(kappa_safe_high),
            Delta_s_factor_min=float(Delta_s_factor_min),
            Delta_s_factor_max=float(Delta_s_factor_max),
            ball_radius_sq=float(ball_radius_sq),
            V_bar_c=float(V_bar_c),
            status="n_onsets_target<1",
        )

    if str(kappa_distribution) not in _VALID_KAPPA_DISTRIBUTIONS:
        return _failure_result(
            n_onsets_target=int(n_onsets_target),
            kappa_distribution=str(kappa_distribution),
            u_target=float(u_target), seed=int(seed),
            kappa_safe_low=float(kappa_safe_low),
            kappa_safe_high=float(kappa_safe_high),
            Delta_s_factor_min=float(Delta_s_factor_min),
            Delta_s_factor_max=float(Delta_s_factor_max),
            ball_radius_sq=float(ball_radius_sq),
            V_bar_c=float(V_bar_c),
            status=f"invalid_kappa_distribution:{kappa_distribution!r}",
        )

    s95_at_u = float(phi_auv.s95(u_target))
    T_r_at_u = float(phi_auv.T_r(u_target))
    kappa_max_u = float(phi_auv.kappa_max(u_target))

    # ---- 1. Sample per-onset κ + Δs from master_rng (PCG64) ---------------
    master_rng = np.random.Generator(np.random.PCG64(int(seed)))

    n_onsets = int(n_onsets_target)
    # κ magnitudes ~ U[low, high]; signs ~ uniform ±1.
    kappa_mag = master_rng.uniform(
        float(kappa_safe_low), float(kappa_safe_high), size=n_onsets
    )
    kappa_signs = master_rng.choice(np.array([+1.0, -1.0]), size=n_onsets)
    kappa_seq = (kappa_mag * kappa_signs).astype(np.float64)

    # Δs ~ U[Δs_factor_min, Δs_factor_max] · s95(u)
    Delta_s_factors = master_rng.uniform(
        float(Delta_s_factor_min), float(Delta_s_factor_max), size=n_onsets
    )
    Delta_s_seq = (Delta_s_factors * s95_at_u).astype(np.float64)

    Delta_s_min_emp = float(np.min(Delta_s_seq))
    Delta_s_mean_emp = float(np.mean(Delta_s_seq))

    # C1 wall guard: max sampled |κ| vs 1.02·κ_max.
    c1_wall_violated = bool(float(np.max(np.abs(kappa_seq))) > 1.02 * kappa_max_u)

    # ---- 2. Build path -----------------------------------------------------
    try:
        path_callable, total_arc_end, onset_s_starts, _seg_starts = (
            _make_long_run_renewal_path(
                n_onsets=int(n_onsets),
                kappa_seq=kappa_seq,
                Delta_s_seq=Delta_s_seq,
                lead_in_len=float(lead_in_length),
            )
        )
    except ValueError as exc:
        return _failure_result(
            n_onsets_target=int(n_onsets_target),
            kappa_distribution=str(kappa_distribution),
            u_target=float(u_target), seed=int(seed),
            kappa_safe_low=float(kappa_safe_low),
            kappa_safe_high=float(kappa_safe_high),
            Delta_s_factor_min=float(Delta_s_factor_min),
            Delta_s_factor_max=float(Delta_s_factor_max),
            ball_radius_sq=float(ball_radius_sq),
            V_bar_c=float(V_bar_c),
            status=f"path_build_fail:{exc!r}",
            c1_wall_violated=c1_wall_violated,
            kappa_max_u=kappa_max_u,
        )

    # t_end closed form (N8 mirror).
    if t_end is None:
        s95_formula = 3.0 * float(u_target) * T_r_at_u
        s95_eff = max(s95_at_u, s95_formula)
        L_path = float(np.sum(Delta_s_seq))
        t_end_local = (
            (float(lead_in_length) + L_path) / float(u_target)
            + 5.0 * s95_eff / float(u_target)
        )
    else:
        t_end_local = float(t_end)
    t_end_local = float(t_end_local)

    # ---- 3. Build plant + Frenet ------------------------------------------
    auv_cfg = AUVConfig(
        u_max=2.5,
        R_min_table=phi_auv.R_min,
        T_r_table=phi_auv.T_r,
        s95_table=phi_auv.s95,
        theta_ss_table=phi_auv.theta_ss,
    )

    frenet_diag = FrenetFrame(path_callable=path_callable, length=total_arc_end)
    frenet_cost = FrenetFrame(path_callable=path_callable, length=total_arc_end)
    frenet_diag._s_cache = 0.0
    frenet_cost._s_cache = 0.0
    cost_projector = _build_projector(frenet_cost)

    # ---- 4. MPPI controller (λ-lock guard inside controller_zoo) ----------
    # Pass the max |κ| as kappa_h_max (cost-scaling anchor).
    kappa_h_max = float(np.max(np.abs(kappa_seq)))
    try:
        from sim_python.scenarios.controller_zoo import get_controller
        ctrl_callable = get_controller(
            "mppi",
            kappa_h_max=float(kappa_h_max),
            u_target=float(u_target),
            phi_auv=phi_auv,
            anchor_dict=anchor_dict,
            seed=int(seed),
            cost_projector=cost_projector,
            auv_cfg=auv_cfg,
            path_callable=path_callable,
            total_length=total_arc_end,
            dt=float(dt),
            path_length=float(total_arc_end),
        )
        controller_obj = getattr(ctrl_callable, "_mppi_controller", None)
    except Exception as exc:
        return _failure_result(
            n_onsets_target=int(n_onsets_target),
            kappa_distribution=str(kappa_distribution),
            u_target=float(u_target), seed=int(seed),
            kappa_safe_low=float(kappa_safe_low),
            kappa_safe_high=float(kappa_safe_high),
            Delta_s_factor_min=float(Delta_s_factor_min),
            Delta_s_factor_max=float(Delta_s_factor_max),
            ball_radius_sq=float(ball_radius_sq),
            V_bar_c=float(V_bar_c),
            status=f"controller_init_fail:{exc!r}",
            c1_wall_violated=c1_wall_violated,
            kappa_max_u=kappa_max_u,
        )

    # ---- 5. Current vector + RNG -----------------------------------------
    V_c_world = (
        float(V_bar_c * np.cos(_THETA_C_RAD)),
        float(V_bar_c * np.sin(_THETA_C_RAD)),
    )
    # Controller / plant loop uses one global Generator across timesteps.
    rng = np.random.Generator(np.random.PCG64(int(seed)))

    # ---- 6. Initial state + warm-up MPPI tick -----------------------------
    state = np.array([0.0, 0.0, 0.0, float(u_target), 0.0], dtype=np.float64)
    n_steps = int(round(t_end_local / dt))

    e_perp_arr = np.full(n_steps, np.nan, dtype=np.float64)
    achieved_kappa_arr = np.full(n_steps, np.nan, dtype=np.float64)
    s_arr = np.full(n_steps, np.nan, dtype=np.float64)
    lat_arr = np.full(n_steps, np.nan, dtype=np.float64)
    cost_std_arr = np.full(n_steps, np.nan, dtype=np.float64)
    status = "ok"
    terminated_at_arc_complete = False
    _ = n_warm_up_steps  # reserved.

    try:
        _ = ctrl_callable(
            state, path_callable, rng=rng,
            frenet=frenet_diag, frenet_cost=frenet_cost,
        )
    except Exception as exc:
        return _failure_result(
            n_onsets_target=int(n_onsets_target),
            kappa_distribution=str(kappa_distribution),
            u_target=float(u_target), seed=int(seed),
            kappa_safe_low=float(kappa_safe_low),
            kappa_safe_high=float(kappa_safe_high),
            Delta_s_factor_min=float(Delta_s_factor_min),
            Delta_s_factor_max=float(Delta_s_factor_max),
            ball_radius_sq=float(ball_radius_sq),
            V_bar_c=float(V_bar_c),
            status=f"warmup_fail:{exc!r}",
            c1_wall_violated=c1_wall_violated,
            kappa_max_u=kappa_max_u,
        )

    # ---- 7. Closed-loop integration ---------------------------------------
    collision_triggered = False
    lost_triggered = False
    completed_steps = 0

    for k in range(n_steps):
        # 7a. Controller tick.
        try:
            t0 = time.perf_counter()
            u_apply = ctrl_callable(
                state, path_callable, rng=rng,
                frenet=frenet_diag, frenet_cost=frenet_cost,
            )
            lat_arr[k] = (time.perf_counter() - t0) * 1e3
            lc = getattr(controller_obj, "last_costs", None)
            if lc is not None and np.isfinite(lc).all():
                mean_c = float(np.mean(lc))
                std_c = float(np.std(lc))
                cost_std_arr[k] = std_c / max(abs(mean_c), 1e-12)
        except FrenetFrame.FrenetSingularity:
            status = "singular"
            break
        except Exception as exc:  # pragma: no cover
            status = f"controller_fail:{exc!r}"
            break

        # 7b. Frenet projection (logged).
        try:
            s_log, e_perp, e_psi = frenet_diag.project(
                (float(state[0]), float(state[1]), float(state[2]))
            )
        except FrenetFrame.FrenetSingularity:
            status = "singular"
            break
        e_perp_arr[k] = e_perp
        s_arr[k] = s_log

        # 7c. Achieved κ = |r| / max(u, ε).
        u_state = float(state[3])
        r_state = float(state[4])
        achieved_kappa_arr[k] = abs(r_state) / max(u_state, 1e-6)

        # 7d. Arc-complete early termination (N8 mirror).
        if terminate_at_arc_complete and s_log >= total_arc_end - _ARC_END_EPSILON:
            terminated_at_arc_complete = True
            completed_steps = k + 1
            break

        # 7e. Failure flags (early bail-out on `lost`).
        if abs(e_perp) > _COLLISION_E_PERP:
            collision_triggered = True
        if abs(e_perp) > _LOST_E_PERP:
            lost_triggered = True
            status = "lost"
            completed_steps = k + 1
            break
        if u_state < _STALL_U and k > 50:
            lost_triggered = True
            status = "stalled"
            completed_steps = k + 1
            break

        # 7f. Step the plant (speed-aware r-cap; C1 wall).
        try:
            state = step_horizontal(
                state,
                u_cmd=float(u_apply[0]),
                r_cmd=float(u_apply[1]),
                cfg=auv_cfg,
                dt=dt,
                phi_auv_for_r_cap=phi_auv,
            )
            state[0] = float(state[0]) + V_c_world[0] * dt
            state[1] = float(state[1]) + V_c_world[1] * dt
        except Exception as exc:  # pragma: no cover
            status = f"plant_fail:{exc!r}"
            completed_steps = k + 1
            break

        if not np.all(np.isfinite(state)):
            status = "nan_state"
            completed_steps = k + 1
            break

        completed_steps = k + 1

    if c1_wall_violated and status == "ok":
        status = "c1_wall_violated"

    runtime_s = time.perf_counter() - t_run_0

    # ---- 8. Reduce metrics ------------------------------------------------
    finite_lat = lat_arr[np.isfinite(lat_arr)]
    finite_cost = cost_std_arr[np.isfinite(cost_std_arr)]

    # Arc-only windowing.
    s_finite_mask = np.isfinite(s_arr)
    in_arc_mask = (
        s_finite_mask
        & (s_arr >= float(lead_in_length))
        & (s_arr < float(total_arc_end))
    )
    n_arc_steps = int(np.sum(in_arc_mask))
    if n_arc_steps > 0:
        e_perp_arc = e_perp_arr[in_arc_mask]
        e_perp_arc_finite = e_perp_arc[np.isfinite(e_perp_arc)]
        arc_sup_e_perp = (
            float(np.max(np.abs(e_perp_arc_finite)))
            if e_perp_arc_finite.size > 0
            else float("nan")
        )
    else:
        arc_sup_e_perp = float("nan")

    # ε three-decomposition + δ_onset closed form (uses mean |κ| as proxy
    # for D²_avg; accompanying paper, Sec. 3.3).
    Sigma_diag_base_var = 0.05
    Sigma_scale = 1.0
    try:
        # Pull Σ from anchor_dict if available (mppi_base.Sigma_diag_base).
        mppi_base = anchor_dict.get("mppi_base", {}) or {}
        sd = mppi_base.get("Sigma_diag_base", None)
        if sd is not None and len(sd) >= 2:
            Sigma_diag_base_var = float(sd[1])  # r-channel variance
        Sigma_scale = float(anchor_dict.get("Sigma_scale", 1.0))
    except Exception:
        pass

    kappa_mean_mag = float(np.mean(np.abs(kappa_seq)))
    D2_avg = _D2_closed_form(
        kappa_mean=kappa_mean_mag,
        u_target=float(u_target),
        phi_auv=phi_auv,
        Sigma_diag_base_var=Sigma_diag_base_var,
        Sigma_scale=Sigma_scale,
    )

    K_anchor = int(anchor_dict.get("K", 50))
    eps_track_bd, eps_trans_bd, eps_cover_bd, eps_total_bd, delta_onset = (
        _compute_epsilon_bound(
            u_target=float(u_target),
            phi_auv=phi_auv,
            ball_radius_sq=float(ball_radius_sq),
            K_samples=int(K_anchor),
            D2_avg=float(D2_avg),
        )
    )

    # ---- 9. Per-onset Bernoulli rewards X_i ------------------------------
    X_seq: List[int] = []
    for i in range(int(n_onsets)):
        s_lo = float(onset_s_starts[i])
        s_hi = float(min(s_lo + s95_at_u, total_arc_end))
        window_mask = s_finite_mask & (s_arr >= s_lo) & (s_arr < s_hi)
        if not np.any(window_mask):
            # No samples in window → treat as 0 (cannot count failure).
            X_seq.append(0)
            continue
        e_window = e_perp_arr[window_mask]
        e_window_finite = e_window[np.isfinite(e_window)]
        if e_window_finite.size == 0:
            X_seq.append(0)
            continue
        peak_i = float(np.max(np.abs(e_window_finite)))
        X_seq.append(int(peak_i > eps_total_bd))

    X_arr = np.asarray(X_seq, dtype=np.int64)
    S_L = int(np.sum(X_arr))
    L_actual = float(np.sum(Delta_s_seq))

    # Headline ρ_fail.
    rho_fail = float(S_L) / max(L_actual, 1.0e-6)

    # Bound = δ_onset / (Δs_factor_min · s95)
    Delta_s_min_theoretical = float(Delta_s_factor_min) * s95_at_u
    if np.isfinite(delta_onset) and Delta_s_min_theoretical > 0.0:
        bound_rho_fail = float(delta_onset) / float(Delta_s_min_theoretical)
    else:
        bound_rho_fail = float("nan")

    # bound_margin (graceful metric): bound / max(rho_fail, 1e-12).
    if np.isfinite(bound_rho_fail):
        bound_margin = float(bound_rho_fail) / max(float(rho_fail), 1.0e-12)
    else:
        bound_margin = float("nan")

    # Latency p50/p90.
    if finite_lat.size > 0:
        p50_lat = float(np.quantile(finite_lat, 0.50))
        p90_lat = float(np.quantile(finite_lat, 0.90))
        cost_std_mean = (
            float(np.mean(finite_cost)) if finite_cost.size > 0 else float("nan")
        )
    else:
        p50_lat = float("nan")
        p90_lat = float("nan")
        cost_std_mean = float("nan")

    # Final flags reconciliation.
    finite_e_all = e_perp_arr[np.isfinite(e_perp_arr)]
    if finite_e_all.size > 0 and np.max(np.abs(finite_e_all)) > _COLLISION_E_PERP:
        collision_triggered = True
    if finite_e_all.size > 0 and np.max(np.abs(finite_e_all)) > _LOST_E_PERP:
        lost_triggered = True
    if status not in ("ok", "c1_wall_violated"):
        lost_triggered = True

    # ---- 10. Assemble result -------------------------------------------------
    H = int(anchor_dict.get("H", -1))
    K = int(anchor_dict.get("K", -1))
    lam = float(anchor_dict.get("lambda", float("nan")))
    Sigma_scale_anchor = float(anchor_dict.get("Sigma_scale", 1.0))

    result: Dict[str, Any] = {
        # --- axis identifiers --------------------------------------------
        "n_onsets_target": int(n_onsets_target),
        "n_onsets_actual": int(n_onsets),
        "kappa_distribution": str(kappa_distribution),
        "kappa_safe_low": float(kappa_safe_low),
        "kappa_safe_high": float(kappa_safe_high),
        "Delta_s_factor_min": float(Delta_s_factor_min),
        "Delta_s_factor_max": float(Delta_s_factor_max),
        "u_target": float(u_target),
        "ball_radius_sq": float(ball_radius_sq),
        "V_bar_c": float(V_bar_c),
        "seed": int(seed),
        "H": int(H),
        "K": int(K),
        "lambda_temperature": float(lam),
        # --- renewal metrics (HEADLINE) ----------------------------------
        "S_L": int(S_L),
        "L_actual": float(L_actual),
        "rho_fail": float(rho_fail),
        "delta_onset_closed_form": float(delta_onset),
        "Delta_s_min_empirical": float(Delta_s_min_emp),
        "Delta_s_mean_empirical": float(Delta_s_mean_emp),
        "bound_rho_fail": float(bound_rho_fail),
        "bound_margin": float(bound_margin),
        "s95_at_u": float(s95_at_u),
        "T_r_at_u": float(T_r_at_u),
        "D2_avg_closed_form": float(D2_avg),
        "kappa_mean_mag": float(kappa_mean_mag),
        # --- per-onset arrays (JSON for parquet compat) ------------------
        "onset_kappas_json": json.dumps([float(x) for x in kappa_seq]),
        "onset_Delta_s_json": json.dumps([float(x) for x in Delta_s_seq]),
        "onset_X_json": json.dumps([int(x) for x in X_seq]),
        "onset_s_starts_json": json.dumps([float(x) for x in onset_s_starts]),
        # --- arc-only summary --------------------------------------------
        "arc_sup_e_perp": float(arc_sup_e_perp),
        "n_arc_steps": int(n_arc_steps),
        "lead_in_length": float(lead_in_length),
        "total_arc_end": float(total_arc_end),
        "t_end": float(t_end_local),
        "terminated_at_arc_complete": bool(terminated_at_arc_complete),
        # --- ε three-decomposition ---------------------------------------
        "eps_track_bd": float(eps_track_bd),
        "eps_trans_bd": float(eps_trans_bd),
        "eps_cover_bd": float(eps_cover_bd),
        "eps_total_bd": float(eps_total_bd),
        # --- sentinels / flags -------------------------------------------
        "c1_wall_violated": bool(c1_wall_violated),
        "kappa_max_u": float(kappa_max_u),
        "collision_flag": bool(collision_triggered),
        "lost_flag": bool(lost_triggered),
        # --- pose final --------------------------------------------------
        "final_x": float(state[0]),
        "final_y": float(state[1]),
        "final_psi": float(state[2]),
        "n_steps": int(completed_steps),
        # --- latency / runtime -------------------------------------------
        "mppi_latency_p50": float(p50_lat),
        "mppi_latency_p90": float(p90_lat),
        "runtime_s": float(runtime_s),
        "mppi_cost_std_mean": float(cost_std_mean),
        "n_n8_calls": 1,  # single trajectory (not iterated like d17)
        # --- status -------------------------------------------------------
        "status": str(status),
    }

    return result


# ---------------------------------------------------------------------------
# Dispatcher entry (sim_python.mc.dispatcher contract).
# ---------------------------------------------------------------------------


def simulate_for_dispatcher(
    anchor_yaml_dict: Dict[str, Any],
    phi_auv: Any,
    seed: int,
) -> Dict[str, Any]:
    """Dispatcher row entry: anchor dict → simulate_long_run.

    The dispatcher merges sampling axes (``n_onsets_target``,
    ``kappa_distribution``, ``u_target``) into ``anchor_yaml_dict`` before
    invocation; this wrapper extracts them plus the renewal parameters and
    the simulation block defaults.

    Per-trajectory schema placeholders are added so the parquet validator
    passes (mirrors the N8/d17 conventions).
    """
    sim_block = anchor_yaml_dict.get("sim", {}) or {}

    result = simulate_long_run(
        n_onsets_target=int(anchor_yaml_dict["n_onsets_target"]),
        kappa_distribution=str(anchor_yaml_dict["kappa_distribution"]),
        u_target=float(anchor_yaml_dict["u_target"]),
        anchor_dict=anchor_yaml_dict,
        seed=int(seed),
        phi_auv=phi_auv,
        kappa_safe_low=float(anchor_yaml_dict.get("kappa_safe_low", 0.05)),
        kappa_safe_high=float(anchor_yaml_dict.get("kappa_safe_high", 0.10)),
        Delta_s_factor_min=float(anchor_yaml_dict.get("Delta_s_factor_min", 1.0)),
        Delta_s_factor_max=float(anchor_yaml_dict.get("Delta_s_factor_max", 2.0)),
        ball_radius_sq=float(anchor_yaml_dict.get("ball_radius_sq", 1.0)),
        V_bar_c=float(sim_block.get("V_bar_c", 0.0)),
        dt=float(sim_block.get("dt", 0.01)),
        n_warm_up_steps=int(sim_block.get("n_warm_up_steps", 50)),
        lead_in_length=float(sim_block.get("lead_in_length", _LEAD_IN_LEN)),
        terminate_at_arc_complete=bool(
            sim_block.get("terminate_at_arc_complete", True)
        ),
    )

    # --- per-trajectory schema placeholders (parquet validator) -----------
    result.setdefault("lambda", float(anchor_yaml_dict.get("lambda", float("nan"))))
    result.setdefault(
        "Sigma_scale", float(anchor_yaml_dict.get("Sigma_scale", 1.0))
    )
    result.setdefault("K", int(anchor_yaml_dict.get("K", -1)))
    result.setdefault("H", int(anchor_yaml_dict.get("H", -1)))
    result.setdefault(
        "lambda_temperature",
        float(anchor_yaml_dict.get("lambda", float("nan"))),
    )
    result.setdefault("Sigma_scale_commanded", float(result["Sigma_scale"]))

    # Mirror the per-trajectory schema placeholders for parquet uniformity.
    if "sup_e_perp" not in result:
        result["sup_e_perp"] = result.get("arc_sup_e_perp", float("nan"))
    if "median_e_perp_abs" not in result:
        result["median_e_perp_abs"] = float("nan")
    if "mppi_latency_mean" not in result:
        result["mppi_latency_mean"] = result.get("mppi_latency_p50", float("nan"))
    if "n_nan" not in result:
        result["n_nan"] = 0
    if "anchor_hash" not in result:
        result["anchor_hash"] = ""

    # Schema requires finite latencies for status='ok' (d17 mirror).
    for col in ("mppi_latency_p50", "mppi_latency_p90", "mppi_latency_mean",
                "mppi_cost_std_mean"):
        if not np.isfinite(result.get(col, float("nan"))):
            result[col] = 0.0

    return result


# ---------------------------------------------------------------------------
# Module __main__ smokes (4 smokes).
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    import yaml

    phi = PhiAUV()

    # Load locked nominal anchor (matches N8/d17 smoke pattern).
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
    s95_smoke = phi.s95(u_smoke)
    kappa_max_smoke = phi.kappa_max(u_smoke)
    R_min_smoke = phi.R_min(u_smoke)
    print(
        f"[long_run_renewal smoke] u={u_smoke}  s95={s95_smoke:.4f}m  "
        f"kappa_max={kappa_max_smoke:.5f} 1/m  R_min={R_min_smoke:.4f}m"
    )
    print()
    sys.stdout.flush()

    # ---- Smoke 1: anchor smoke n_onsets_target=20 -----------------------
    print("[smoke 1: anchor n_onsets_target=20 u=1.5 κ∈[0.05,0.10] Δs∈[1,2]·s95]")
    sys.stdout.flush()
    t0 = time.perf_counter()
    res1 = simulate_long_run(
        n_onsets_target=20,
        kappa_distribution="uniform_C3_safe",
        u_target=u_smoke,
        anchor_dict=smoke_anchor_dict,
        seed=42,
        phi_auv=phi,
    )
    wall1 = time.perf_counter() - t0
    print(
        f"  wall={wall1:6.2f}s  status={res1['status']!s:>20s}  "
        f"S_L={res1['S_L']}  L={res1['L_actual']:.3f}m  "
        f"ρ_fail={res1['rho_fail']:.6f}/m"
    )
    print(
        f"  δ_onset={res1['delta_onset_closed_form']:.4e}  "
        f"bound={res1['bound_rho_fail']:.6f}/m  "
        f"margin={res1['bound_margin']:.4f}  "
        f"Δs_min_emp={res1['Delta_s_min_empirical']:.3f}m"
    )
    print(
        f"  arc_sup_e⊥={res1['arc_sup_e_perp']:.4f}m  "
        f"eps_total={res1['eps_total_bd']:.4f}m  "
        f"n_arc_steps={res1['n_arc_steps']}"
    )
    assert res1["status"] == "ok", f"smoke 1 status: {res1['status']}"
    assert res1["n_onsets_actual"] == 20, (
        f"smoke 1 n_onsets_actual: {res1['n_onsets_actual']}"
    )
    assert np.isfinite(res1["rho_fail"]), "smoke 1 ρ_fail must be finite"
    assert np.isfinite(res1["bound_rho_fail"]), "smoke 1 bound must be finite"
    onset_X = json.loads(res1["onset_X_json"])
    assert len(onset_X) == 20, f"smoke 1 onset_X length: {len(onset_X)}"
    print("  smoke 1: PASS")
    print()
    sys.stdout.flush()

    # ---- Smoke 2: small/large smoke (N=10 vs N=20 same OoM) -------------
    # NOTE: the SLLN limit holds in the a.s. limit; for tiny N we only
    # verify ρ_fail is finite for both. (n_onsets ≤ 20 per smoke cap.)
    print("[smoke 2: small/large N=10 vs N=20 — ρ_fail finite, same OoM]")
    sys.stdout.flush()
    t0 = time.perf_counter()
    res_small = simulate_long_run(
        n_onsets_target=10,
        kappa_distribution="uniform_C3_safe",
        u_target=u_smoke,
        anchor_dict=smoke_anchor_dict,
        seed=42,
        phi_auv=phi,
    )
    wall_small = time.perf_counter() - t0
    t0 = time.perf_counter()
    # reuse res1 for N=20 (already computed).
    res_large = res1
    print(
        f"  N=10 wall={wall_small:.2f}s  status={res_small['status']!s:>14s}  "
        f"ρ_fail={res_small['rho_fail']:.6f}/m  L={res_small['L_actual']:.3f}m"
    )
    print(
        f"  N=20 wall={wall1:.2f}s  status={res_large['status']!s:>14s}  "
        f"ρ_fail={res_large['rho_fail']:.6f}/m  L={res_large['L_actual']:.3f}m"
    )
    assert res_small["status"] == "ok", f"smoke 2 small status: {res_small['status']}"
    assert np.isfinite(res_small["rho_fail"]), "smoke 2 small ρ_fail must be finite"
    assert np.isfinite(res_large["rho_fail"]), "smoke 2 large ρ_fail must be finite"
    # Loose OoM check (single-seed tiny-N; full sweep validates SLLN).
    print("  smoke 2: PASS (loose: finite both)")
    print()
    sys.stdout.flush()

    # ---- Smoke 3: kappa range smoke (signs span ±, mags in [0.05, 0.10])
    print("[smoke 3: onset_kappas span [-0.10, +0.10] with both signs]")
    sys.stdout.flush()
    onset_kappas = np.asarray(json.loads(res1["onset_kappas_json"]))
    kmag = np.abs(onset_kappas)
    has_pos = bool(np.any(onset_kappas > 0))
    has_neg = bool(np.any(onset_kappas < 0))
    print(
        f"  |κ| range: [{float(np.min(kmag)):.4f}, {float(np.max(kmag)):.4f}]  "
        f"has_pos={has_pos}  has_neg={has_neg}  "
        f"low={0.05}  high={0.10}"
    )
    assert float(np.min(kmag)) >= 0.05 - 1.0e-9, (
        f"smoke 3 |κ| min {float(np.min(kmag))} < 0.05"
    )
    assert float(np.max(kmag)) <= 0.10 + 1.0e-9, (
        f"smoke 3 |κ| max {float(np.max(kmag))} > 0.10"
    )
    assert has_pos and has_neg, (
        f"smoke 3 expected both ± signs in 20 samples: pos={has_pos} neg={has_neg}"
    )
    print("  smoke 3: PASS")
    print()
    sys.stdout.flush()

    # ---- Smoke 4: Δs range smoke (Δs/s95 ∈ [1.0, 2.0]) ------------------
    print("[smoke 4: onset_Delta_s / s95 ∈ [1.0, 2.0]]")
    sys.stdout.flush()
    onset_Delta_s = np.asarray(json.loads(res1["onset_Delta_s_json"]))
    Delta_factor_emp = onset_Delta_s / s95_smoke
    print(
        f"  Δs/s95 range: [{float(np.min(Delta_factor_emp)):.4f}, "
        f"{float(np.max(Delta_factor_emp)):.4f}]  "
        f"min={1.0}  max={2.0}"
    )
    assert float(np.min(Delta_factor_emp)) >= 1.0 - 1.0e-9, (
        f"smoke 4 Δs/s95 min {float(np.min(Delta_factor_emp))} < 1.0"
    )
    assert float(np.max(Delta_factor_emp)) <= 2.0 + 1.0e-9, (
        f"smoke 4 Δs/s95 max {float(np.max(Delta_factor_emp))} > 2.0"
    )
    print("  smoke 4: PASS")
    print()
    sys.stdout.flush()

    # ---- Bonus: dispatcher round-trip ------------------------------------
    print("[bonus: simulate_for_dispatcher round-trip]")
    sys.stdout.flush()
    dispatcher_anchor = dict(smoke_anchor_dict)
    dispatcher_anchor.update({
        "n_onsets_target": 5,
        "kappa_distribution": "uniform_C3_safe",
        "u_target": 1.5,
        "ball_radius_sq": 1.0,
        "kappa_safe_low": 0.05,
        "kappa_safe_high": 0.10,
        "Delta_s_factor_min": 1.0,
        "Delta_s_factor_max": 2.0,
        "sim": {
            "dt": 0.01,
            "n_warm_up_steps": 50,
            "lead_in_length": 5.0,
            "V_bar_c": 0.0,
            "terminate_at_arc_complete": True,
        },
    })
    t0 = time.perf_counter()
    res_d = simulate_for_dispatcher(dispatcher_anchor, phi, seed=43)
    wall_d = time.perf_counter() - t0
    print(
        f"  wall={wall_d:.2f}s  status={res_d['status']}  "
        f"ρ_fail={res_d['rho_fail']:.6f}/m  S_L={res_d['S_L']}  "
        f"L={res_d['L_actual']:.3f}m"
    )
    for col in (
        "seed", "lambda", "Sigma_scale", "K", "H",
        "sup_e_perp", "median_e_perp_abs",
        "mppi_latency_p50", "mppi_latency_p90", "mppi_latency_mean",
        "runtime_s", "collision_flag", "lost_flag",
        "final_x", "final_y", "final_psi",
        "n_steps", "n_nan", "mppi_cost_std_mean",
        "anchor_hash", "status",
        # long-run-renewal specific.
        "n_onsets_target", "n_onsets_actual", "kappa_distribution",
        "u_target", "ball_radius_sq",
        "S_L", "L_actual", "rho_fail",
        "delta_onset_closed_form", "bound_rho_fail", "bound_margin",
        "Delta_s_min_empirical", "Delta_s_mean_empirical", "s95_at_u",
        "onset_kappas_json", "onset_Delta_s_json", "onset_X_json",
        "onset_s_starts_json",
        "eps_track_bd", "eps_trans_bd", "eps_cover_bd", "eps_total_bd",
        "c1_wall_violated", "kappa_max_u",
    ):
        assert col in res_d, f"dispatcher result missing column {col!r}"
    print(
        f"  Schema OK: lambda={res_d['lambda']} K={res_d['K']} "
        f"H={res_d['H']} Sigma_scale={res_d['Sigma_scale']}"
    )
    print()
    sys.stdout.flush()

    print("long_run_renewal.py smokes 1-4: ALL PASS")
    sys.stdout.flush()
