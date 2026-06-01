"""Pitch step-response time-constant fit + tick-convergence gate.

Open-loop plant-characterization post-processing (NO MPPI). Fits the pitch
step-response time constant ``T_pitch`` from a `pitch_transient.run_pitch_step`
CSV/DataFrame and resolves the tick-rate convergence caveat across a
``ticks_per_sec`` sweep, to anchor the vertical bandwidth (C2) condition for the
full-order HoloOcean simulation (truth = Fossen full-order torpedo). The
methodology mirrors the published torpedo-AUV baseline study's turn-transient
analysis.

Notes
-----
- Vertical C2 condition (accompanying paper, Sec. 3.2): the pitch/depth-channel
  transient time constant the closed-loop tracker must respect — ``T_pitch`` is
  its empirical anchor. C2 is the dynamics-feasibility wall, here for the
  vertical/pitch channel.
- ``fit_first_order_tau`` uses the same log-linear first-order estimator as the
  turn-transient fit in the published torpedo-AUV baseline study, with the same
  defaults ``lo=0.05, hi=0.90``, so the pitch ``T_pitch`` is fitted by the
  identical estimator as the baseline yaw-rate ``T_r``.
- Pitch input + state readout convention follows the published torpedo-AUV
  baseline study (anti-symmetric stern planes, ``+pitch = nose-up``).
- Tick-rate caveat: HoloOcean's Fossen integration step == tick period, so
  sub-second transients need ``dt ≪ T``; 30 Hz under-resolves (~23% s95 bias at
  30 Hz), 300 Hz already converged (<1% vs 600 Hz). Hence the {30,100,300,600}
  sweep and the 5% gate below.

The analysis layer is pure-numpy and locally runnable. A ``__main__`` self-test
recovers a known ``tau`` from a synthetic first-order curve (NO holoocean,
NO sim).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


# ===========================================================================
# (1) First-order time-constant fit — same estimator as the turn-transient fit
#     in the published torpedo-AUV baseline study.
# ===========================================================================
def fit_first_order_tau(
    t: np.ndarray,
    y: np.ndarray,
    y_ss: float,
    lo: float = 0.05,
    hi: float = 0.90,
) -> Optional[Tuple[float, float, int]]:
    """Log-linear fit of a rising first-order step response.

    For a rising first-order step ``y = y_ss·(1 - exp(-(t - t0)/T))`` this does a
    log-linear least-squares fit, keeping only samples with ``y/y_ss ∈ [lo, hi]``
    (avoids the noisy bottom end and the saturated top end). Returns
    ``(T, t0, n_pts)`` or ``None`` if the fit is degenerate.

    Uses the same log-linear estimator as the turn-transient fit in the
    published torpedo-AUV baseline study, with the same defaults
    ``lo=0.05, hi=0.90``. The pitch ``T_pitch`` is therefore fitted by the
    identical estimator as the baseline yaw-rate ``T_r`` so the two transients
    are directly comparable.

    Parameters
    ----------
    t : np.ndarray
        Time samples (s), monotonically increasing.
    y : np.ndarray
        The rising signal (e.g. ``|pitch_deg|``), same length as ``t``.
    y_ss : float
        Steady-state asymptote (> 0). The fit normalises by this.
    lo, hi : float
        Fractional ``y/y_ss`` window kept for the fit.

    Returns
    -------
    (T, t0, n_pts) or None
        ``T`` is the first-order time constant (s), ``t0`` the fitted onset
        offset (s), ``n_pts`` the number of samples used. ``None`` if
        ``y_ss <= 0``, fewer than 5 in-window points, or a non-decaying slope.
    """
    if y_ss <= 0:
        return None
    yn = np.asarray(y) / y_ss
    mask = (yn > lo) & (yn < hi)
    if mask.sum() < 5:
        return None
    tt = np.asarray(t)[mask]
    z = np.log(1.0 - yn[mask])          # = -(t - t0)/T
    A = np.column_stack([tt, np.ones_like(tt)])
    sol, *_ = np.linalg.lstsq(A, z, rcond=None)
    slope, intercept = sol
    if slope >= 0:
        return None
    T = -1.0 / slope
    t0 = intercept * T                   # intercept = t0 / T
    return float(T), float(t0), int(mask.sum())


def _r2_first_order(
    t: np.ndarray, y: np.ndarray, y_ss: float, T: float, t0: float
) -> float:
    """Coefficient of determination of the fitted first-order curve vs ``y``.

    Evaluates ``ŷ(t) = y_ss·(1 - exp(-(t - t0)/T))`` on the full record and
    returns ``R²`` against ``y`` (not just the fit window — a stricter check
    that the whole transient is first-order). Returns NaN if ``y`` is constant.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    y_hat = y_ss * (1.0 - np.exp(-(t - t0) / T))
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


# ===========================================================================
# (2) Pitch-transient fit — wraps fit_first_order_tau for a pitch step CSV.
# ===========================================================================
def fit_pitch_transient(
    df: Any,
    *,
    fit_window: float = 10.0,
) -> Dict[str, float]:
    """Fit ``T_pitch`` (pitch step-response time constant) from one transient.

    Mirrors the published torpedo-AUV baseline study's analysis flow: the steady
    pitch ``pitch_ss`` is the mean over the last ``fit_window`` seconds; the
    rising signal is ``|pitch_deg - 0|`` (the step starts from ~level flight),
    and ``T_pitch`` is the log-linear first-order time constant of ``|pitch_deg|``
    toward ``|pitch_ss|``. Also reports the peak pitch rate ``q_peak`` and the
    full-record ``r2`` of the fitted first-order curve.

    The pitch sign is preserved by fitting magnitudes (``+pitch = nose-up``); the
    C2 anchor is the time constant, sign-independent.

    Parameters
    ----------
    df : pandas.DataFrame
        A `pitch_transient.run_pitch_step` frame with at least columns
        ``t``, ``pitch_deg``, ``q`` (pitch rate, rad/s). Accepts the full
        pitch-transient schema.
    fit_window : float
        Steady-state averaging window = last N seconds (default 10.0,
        matching ``stage_HB_pitch.yaml``).

    Returns
    -------
    dict
        ``{T_pitch, pitch_ss, q_peak, r2}``. ``T_pitch`` / ``r2`` are NaN if the
        first-order fit is degenerate (e.g. transient not settled).
    """
    t = np.asarray(df["t"], dtype=float)
    pitch_deg = np.asarray(df["pitch_deg"], dtype=float)
    q = np.asarray(df["q"], dtype=float)  # pitch rate (rad/s)

    t_last = float(t[-1])
    steady_mask = t >= (t_last - fit_window)
    if steady_mask.sum() < 5:
        steady_mask = t >= max(0.0, t_last * 0.75)

    pitch_ss = float(np.mean(pitch_deg[steady_mask]))
    # Rising magnitude signal: |pitch| climbing toward |pitch_ss| (the fit takes
    # a positive rising quantity; pitch may be nose-up + or nose-down -).
    y = np.abs(pitch_deg)
    y_ss = abs(pitch_ss)
    q_peak = float(np.max(np.abs(q)))

    fo = fit_first_order_tau(t, y, y_ss)
    if fo is None:
        T_pitch = float("nan")
        r2 = float("nan")
    else:
        T_pitch, t0, _ = fo
        r2 = _r2_first_order(t, y, y_ss, T_pitch, t0)

    return {
        "T_pitch": float(T_pitch),
        "pitch_ss": float(pitch_ss),
        "q_peak": float(q_peak),
        "r2": float(r2),
    }


def robust_pitch_metrics(df: Any, *, fit_window: float = 10.0) -> Dict[str, float]:
    """Robust pitch-transient timescale, valid when the response is S-shaped.

    Empirical finding: the HoloOcean Fossen pitch step response is a smooth
    **monotonic S-curve** (flat 0->~2 s while surge spins up from rest, then a
    steep rise, settling by ~12 s to pitch_ss=-34.3 deg at +10 deg anti-symmetric
    stern planes). The first-order log-linear `tau` (`fit_pitch_transient`) was
    designed for an already-cruising yaw transient and fits this S-curve poorly
    (r2 < 0) because the surge-coupled onset breaks log-linearity. The **63% rise
    time** (`T63`) is the robust first-order-equivalent timescale for the
    vertical C2 anchor (accompanying paper, Sec. 3.2); it is sign-independent and
    insensitive to the onset shape.

    Returns ``{pitch_ss, t_onset, T63, t10_90, t_settle}`` (seconds, from the
    effective step onset = first |pitch| > 2% of |pitch_ss|).
    """
    t = np.asarray(df["t"], dtype=float)
    p = np.asarray(df["pitch_deg"], dtype=float)
    p_ss = float(np.mean(p[t >= t[-1] - fit_window]))
    thr = 0.02 * abs(p_ss)
    on_idx = int(np.argmax(np.abs(p) > thr))
    t_on = float(t[on_idx])

    def _t_frac(frac: float) -> float:
        target = abs(frac * p_ss)
        m = np.abs(p) >= target
        i = int(np.argmax(m)) if m.any() else len(t) - 1
        return float(t[i] - t_on)

    t63, t10, t90 = _t_frac(0.632), _t_frac(0.10), _t_frac(0.90)
    band = 0.02 * abs(p_ss)
    settled = np.abs(p - p_ss) <= band
    ts_idx = len(t) - 1
    for i in range(len(t)):
        if settled[i:].all():
            ts_idx = i
            break
    return {
        "pitch_ss": p_ss,
        "t_onset": t_on,
        "T63": t63,
        "t10_90": t90 - t10,
        "t_settle": float(t[ts_idx] - t_on),
    }


# ===========================================================================
# (3) Tick-convergence gate — 30 Hz caveat resolution.
# ===========================================================================
def tick_convergence(results: Dict[int, float]) -> Dict[str, Any]:
    """Resolve the tick-rate convergence gate from per-rate ``T_pitch``.

    The fit is *tick-converged* when

        ``|T_pitch(300) - T_pitch(600)| / T_pitch(600) < 0.05``  (5%)

    i.e. halving the integration step from 600 Hz to 300 Hz changes ``T_pitch``
    by < 5%. We also surface ``T_pitch(30)`` so the report can show the 30 Hz
    default differs materially (documenting the 30 Hz caveat).

    Parameters
    ----------
    results : dict[int, float]
        Map ``ticks_per_sec -> T_pitch`` (e.g. ``{30: .., 100: .., 300: ..,
        600: ..}``). Must contain keys 300 and 600 for the gate.

    Returns
    -------
    dict
        ``{converged: bool, rel_300_600: float, T_pitch_30: float,
           T_pitch_300: float, T_pitch_600: float, gate: 0.05}``.
        ``converged`` is False (and ``rel_300_600`` NaN) if 300/600 are absent
        or ``T_pitch(600)`` is non-finite/zero.
    """
    t300 = results.get(300, float("nan"))
    t600 = results.get(600, float("nan"))
    t30 = results.get(30, float("nan"))
    gate = 0.05

    if (
        np.isfinite(t300)
        and np.isfinite(t600)
        and abs(t600) > 0.0
    ):
        rel_300_600 = abs(t300 - t600) / abs(t600)
        converged = bool(rel_300_600 < gate)
    else:
        rel_300_600 = float("nan")
        converged = False

    return {
        "converged": converged,
        "rel_300_600": float(rel_300_600),
        "T_pitch_30": float(t30),
        "T_pitch_300": float(t300),
        "T_pitch_600": float(t600),
        "gate": gate,
    }


# ===========================================================================
# Pure-numpy __main__ self-test (NO holoocean / NO sim).
#
# Recovers a known time constant from a synthetic first-order rising curve
# y = y_ss·(1 - exp(-t/tau)) and exercises the tick-convergence gate on
# synthetic per-rate values. Runs locally — needs only numpy.
# ===========================================================================
if __name__ == "__main__":
    print("pitch_fit self-test (pure numpy; no holoocean) ...")

    # --- (1) fit_first_order_tau recovers tau from a clean synthetic curve ---
    tau_true = 1.37
    y_ss_true = 12.5  # deg (a plausible steady pitch magnitude)
    t = np.linspace(0.0, 30.0, 3001)  # 30 s @ 100 Hz, like the pitch-step record
    y = y_ss_true * (1.0 - np.exp(-t / tau_true))
    fo = fit_first_order_tau(t, y, y_ss_true)
    assert fo is not None, "fit returned None on a clean first-order curve"
    tau_fit, t0_fit, n_pts = fo
    assert abs(tau_fit - tau_true) < 1e-3, f"tau {tau_fit} != {tau_true}"
    assert abs(t0_fit) < 1e-3, f"t0 {t0_fit} should be ~0 for a t0=0 curve"
    assert n_pts >= 5, f"too few in-window points: {n_pts}"
    print(f"  fit tau     synthetic tau={tau_true} → fit={tau_fit:.6f} "
          f"(t0={t0_fit:+.2e}, n={n_pts})  OK")

    # --- R² of the fitted curve is ~1 on the clean record --------------------
    r2 = _r2_first_order(t, y, y_ss_true, tau_fit, t0_fit)
    assert r2 > 0.999, f"R² {r2} not ~1 on a clean curve"
    print(f"  fit R²      {r2:.8f} (clean curve → ~1)  OK")

    # --- fit_pitch_transient via a synthetic DataFrame-like dict -------------
    # Build a fake nose-down (negative) pitch transient so sign handling is
    # exercised: pitch_deg = -y_ss·(1 - exp(-t/tau)); q = d(pitch)/dt.
    pitch_deg = -y_ss_true * (1.0 - np.exp(-t / tau_true))
    q_radps = np.deg2rad(
        -y_ss_true / tau_true * np.exp(-t / tau_true)
    )  # analytic pitch rate (rad/s)
    df = {"t": t, "pitch_deg": pitch_deg, "q": q_radps}
    out = fit_pitch_transient(df, fit_window=10.0)
    assert abs(out["T_pitch"] - tau_true) < 1e-2, \
        f"T_pitch {out['T_pitch']} != {tau_true}"
    assert abs(out["pitch_ss"] + y_ss_true) < 0.2, \
        f"pitch_ss {out['pitch_ss']} != {-y_ss_true}"
    assert out["q_peak"] > 0.0, "q_peak should be positive (magnitude)"
    assert out["r2"] > 0.99, f"transient R² {out['r2']} not ~1"
    print(f"  fit_pitch   T_pitch={out['T_pitch']:.4f}s, "
          f"pitch_ss={out['pitch_ss']:+.2f}°, q_peak={out['q_peak']:.4f} rad/s, "
          f"r2={out['r2']:.5f}  OK")

    # --- (3) tick_convergence gate: converged vs not-converged cases ---------
    # Converged: 300 and 600 agree to <5%; 30 differs materially (caveat).
    conv = tick_convergence({30: 1.80, 100: 1.45, 300: 1.382, 600: 1.370})
    assert conv["converged"] is True, "should be converged (300↔600 <5%)"
    assert conv["rel_300_600"] < 0.05, f"rel {conv['rel_300_600']} !< 0.05"
    assert abs(conv["T_pitch_30"] - 1.80) < 1e-9, "T_pitch_30 not surfaced"
    rel30 = abs(conv["T_pitch_30"] - conv["T_pitch_600"]) / conv["T_pitch_600"]
    assert rel30 > 0.05, "30 Hz should differ materially (the caveat)"
    print(f"  tick gate   CONVERGED rel(300,600)={conv['rel_300_600']:.4f} <0.05; "
          f"30Hz differs {rel30 * 100:.1f}% (caveat)  OK")

    # Not converged: 300 and 600 disagree by >5% → gate fails (raise ceiling).
    notconv = tick_convergence({30: 2.0, 100: 1.7, 300: 1.30, 600: 1.10})
    assert notconv["converged"] is False, "should NOT be converged (>5%)"
    assert notconv["rel_300_600"] >= 0.05, "rel should exceed gate"
    print(f"  tick gate   NOT-CONVERGED rel(300,600)={notconv['rel_300_600']:.4f} "
          f"≥0.05 (would raise ceiling to 1000 Hz)  OK")

    # Missing 300/600 → gracefully not-converged, NaN rel.
    miss = tick_convergence({30: 1.8, 100: 1.5})
    assert miss["converged"] is False and not np.isfinite(miss["rel_300_600"]), \
        "missing 300/600 must yield not-converged + NaN rel"
    print("  tick gate   missing 300/600 → not-converged, NaN rel  OK")

    print("pitch_fit self-test PASS (synthetic tau recovery + tick gate; "
          "no holoocean, no sim).")
