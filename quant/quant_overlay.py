"""
quant_overlay.py
================
Unified quantitative overlay: Kalman smoother, GARCH-adaptive threshold,
HMM regime gate, and Meta-Labeling sizing factor.

Exposes the same model math in BOTH a scalar (per-bar, stateful) and a
vectorized (array) form.  The vectorized path runs the identical scalar step
functions inside a loop, so the two CANNOT produce different results on the
same input.  Phase 0.5 adds a formal parity test to enforce this.

Phase 0.3 status: ALL models default OFF (flags False).
Behaviour is byte-identical to the pre-overlay engine — identity pass-throughs
everywhere.  Phases A–D activate models one at a time.

Public API (imported by both decision families):
    QuantConfig   — frozen per-(strategy, asset, tf) parameter set
    OverlayResult — result of one scalar step or one vectorized bar
    QuantOverlay  — stateful scalar overlay (one instance per (asset, tf))
    overlay_vec   — stateless vectorized wrapper over QuantOverlay.step()
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Configuration ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class QuantConfig:
    """Per-(strategy, asset, timeframe) quant overlay parameters.

    All flags default False so the overlay is a no-op until a phase activates
    a model.  Persisted inside the strategy JSON ``meta`` dict (Phase 0.4).

    Kalman (Phase D)
    ----------------
    use_kalman   — enable Kalman smoother on the S-score
    kalman_Q     — process-noise covariance  (higher → tracks faster)
    kalman_R     — observation-noise covariance (higher → smoother)

    GARCH threshold + sizing (Phase A)
    -----------------------------------
    use_garch_threshold — scale trigger T_base by (σ_t/σ̄)^γ
    garch_gamma         — exponent γ; 1.0 = linear scaling
    garch_T_min_factor  — lower clamp on T_t/T_base ratio
    garch_T_max_factor  — upper clamp on T_t/T_base ratio
    use_garch_sizing    — compute position-size multiplier m_vol = σ̄/σ_t
    garch_m_vol_min     — floor on m_vol
    garch_m_vol_max     — ceiling on m_vol

    HMM regime (Phase C)
    --------------------
    use_hmm  — enable HMM regime gate + graded sizing factor
    hmm_tau  — minimum P_trend to pass the gate (hard gate only; graded sizing
               uses the full P_trend value regardless of τ)

    Meta-Labeling (Phase B)
    -----------------------
    use_meta  — enable meta-labeling sizing factor
    meta_p0   — calibration floor: f(p) = clamp((p - p0)/(1 - p0), 0, 1)
    """

    # Kalman
    use_kalman: bool  = False
    kalman_Q:   float = 1e-4
    kalman_R:   float = 1e-2

    # GARCH adaptive threshold
    use_garch_threshold: bool  = False
    garch_gamma:         float = 1.0
    garch_T_min_factor:  float = 0.5
    garch_T_max_factor:  float = 2.0

    # GARCH vol sizing
    use_garch_sizing: bool  = False
    garch_m_vol_min:  float = 0.1
    garch_m_vol_max:  float = 2.0

    # HMM regime
    use_hmm:  bool  = False
    hmm_tau:  float = 0.5

    # Meta-Labeling
    use_meta:    bool  = False
    meta_p0:     float = 0.5
    meta_p_skip: float = 0.0   # extreme floor: if p_meta < meta_p_skip and use_meta → skip


# ── Result container ───────────────────────────────────────────────────────────

@dataclass
class OverlayResult:
    """Output from one bar of the quant overlay.

    When all flags are OFF these are identity values that leave the entry
    decision and position sizing unchanged:
        s_hat         == raw S-score passed in
        T_t           == T_base passed in
        m_vol         == 1.0
        regime_factor == 1.0
        gate_pass     == True
        p_meta_factor == 1.0
    """
    s_hat:         float  # Kalman-smoothed S-score (= raw S when Kalman OFF)
    T_t:           float  # GARCH-adaptive threshold (= T_base when GARCH OFF)
    m_vol:         float  # vol sizing multiplier    (= 1.0  when GARCH sizing OFF)
    regime_factor: float  # HMM graded factor ∈[0,1] (= 1.0  when HMM OFF)
    gate_pass:     bool   # HMM hard gate            (= True when HMM OFF)
    p_meta_factor: float  # Meta sizing factor ∈[0,1] (= 1.0 when Meta OFF)


# ── Core scalar step functions (pure, shared by both paths) ────────────────────
#
# These functions contain the only copy of each model's math.  Both QuantOverlay
# and overlay_vec call them — drift between the two forms is structurally impossible.

def _kalman_step(
    s: float,
    s_hat_prev: float,
    P_prev: float,
    Q: float,
    R: float,
) -> tuple[float, float]:
    """One Kalman filter update step.  Returns (s_hat_t, P_t).

    K_t  = (P_{t-1}+Q) / (P_{t-1}+Q+R)
    Ŝ_t  = Ŝ_{t-1} + K_t·(S_t − Ŝ_{t-1})
    P_t  = (1 − K_t)·(P_{t-1}+Q)
    """
    P_pred = P_prev + Q
    K      = P_pred / (P_pred + R)
    s_hat  = s_hat_prev + K * (s - s_hat_prev)
    P_new  = (1.0 - K) * P_pred
    return s_hat, P_new


def _garch_step(
    T_base: float,
    sigma_t: float,
    sigma_bar: float,
    gamma: float,
    T_min_factor: float,
    T_max_factor: float,
    m_vol_min: float,
    m_vol_max: float,
) -> tuple[float, float]:
    """GARCH-adaptive threshold and vol sizing multiplier.

    T_t   = clamp(T_base·(σ_t/σ̄)^γ,  T_base·min_f, T_base·max_f)
    m_vol = clamp(σ̄/σ_t,              m_vol_min,    m_vol_max)

    Falls back to (T_base, 1.0) when σ_bar or σ_t ≤ 0 (degenerate / not yet
    estimated).
    """
    if sigma_bar <= 0.0 or sigma_t <= 0.0:
        return T_base, 1.0
    ratio     = sigma_t / sigma_bar
    T_t_raw   = T_base * (ratio ** gamma)
    T_t       = float(min(max(T_t_raw,  T_base * T_min_factor), T_base * T_max_factor))
    m_vol_raw = sigma_bar / sigma_t
    m_vol     = float(min(max(m_vol_raw, m_vol_min), m_vol_max))
    return T_t, m_vol


def _hmm_step(P_trend: float, tau: float) -> tuple[float, bool]:
    """HMM regime graded factor and hard gate.

    regime_factor = clamp(P_trend, 0, 1)
    gate_pass     = regime_factor >= tau
    """
    regime_factor = float(min(max(P_trend, 0.0), 1.0))
    gate_pass     = regime_factor >= tau
    return regime_factor, gate_pass


def _meta_step(p_meta: float, p0: float) -> float:
    """Meta-Labeling sizing factor.

    f(p) = clamp((p_meta − p0) / (1 − p0), 0, 1)
    """
    if p0 >= 1.0:
        return 0.0
    raw = (p_meta - p0) / (1.0 - p0)
    return float(min(max(raw, 0.0), 1.0))


# ── Scalar overlay (stateful, per-(asset, tf)) ─────────────────────────────────

class QuantOverlay:
    """Stateful quant overlay for the scalar (per-bar) execution path.

    One instance per (asset, tf) pair.  Call reset() on asset/TF switch or
    when the strategy is reloaded — matches the lifecycle of the existing
    (asset, tf) indicator state in engine.py.

    Typical usage:
        overlay = QuantOverlay(config)
        overlay.reset()
        for bar in bars:
            result = overlay.step(s=bar.mtf_score, T_base=trigger,
                                  sigma_t=..., sigma_bar=...,
                                  P_trend=..., p_meta=...)
            # use result.s_hat, result.T_t, result.m_vol, ...
    """

    def __init__(self, config: QuantConfig = QuantConfig()) -> None:
        self.cfg = config
        # Kalman state
        self._kal_s_hat: float = 0.0
        self._kal_P:     float = 1.0
        self._kal_init:  bool  = False

    def reset(self) -> None:
        """Reset all stateful model state.  Call on asset/TF switch or reload."""
        self._kal_s_hat = 0.0
        self._kal_P     = 1.0
        self._kal_init  = False

    def step(
        self,
        s:         float,
        T_base:    float,
        sigma_t:   float = 0.0,   # current GARCH/rolling σ; 0 → GARCH inactive
        sigma_bar: float = 0.0,   # long-run average σ;      0 → GARCH inactive
        P_trend:   float = 1.0,   # HMM P(trend); 1.0 → HMM inactive / full pass
        p_meta:    float = 1.0,   # Meta win prob; 1.0 → Meta inactive / full size
    ) -> OverlayResult:
        """Process a single bar.  Returns identity values when all flags are OFF."""
        cfg = self.cfg

        # ── Kalman ────────────────────────────────────────────────────────────
        if cfg.use_kalman:
            if not self._kal_init:
                # Seed with the first observed score so the filter doesn't
                # start from zero (avoids a cold-start spike on the first bar).
                self._kal_s_hat = s
                self._kal_P     = 1.0
                self._kal_init  = True
            s_hat, self._kal_P = _kalman_step(
                s, self._kal_s_hat, self._kal_P, cfg.kalman_Q, cfg.kalman_R
            )
            self._kal_s_hat = s_hat
        else:
            s_hat = s  # identity

        # ── GARCH threshold / sizing ──────────────────────────────────────────
        if cfg.use_garch_threshold or cfg.use_garch_sizing:
            T_t_raw, m_vol_raw = _garch_step(
                T_base, sigma_t, sigma_bar,
                cfg.garch_gamma, cfg.garch_T_min_factor, cfg.garch_T_max_factor,
                cfg.garch_m_vol_min, cfg.garch_m_vol_max,
            )
            T_t   = T_t_raw   if cfg.use_garch_threshold else T_base
            m_vol = m_vol_raw if cfg.use_garch_sizing     else 1.0
        else:
            T_t   = T_base
            m_vol = 1.0

        # ── HMM ──────────────────────────────────────────────────────────────
        if cfg.use_hmm:
            regime_factor, gate_pass = _hmm_step(P_trend, cfg.hmm_tau)
        else:
            regime_factor = 1.0
            gate_pass     = True

        # ── Meta-Labeling ─────────────────────────────────────────────────────
        if cfg.use_meta:
            p_meta_factor = _meta_step(p_meta, cfg.meta_p0)
        else:
            p_meta_factor = 1.0

        return OverlayResult(
            s_hat         = s_hat,
            T_t           = T_t,
            m_vol         = m_vol,
            regime_factor = regime_factor,
            gate_pass     = gate_pass,
            p_meta_factor = p_meta_factor,
        )


# ── Vectorized overlay ─────────────────────────────────────────────────────────

def overlay_vec(
    s_arr:        np.ndarray,
    T_base:       float,
    config:       QuantConfig       = QuantConfig(),
    sigma_t_arr:  Optional[np.ndarray] = None,
    sigma_bar:    float             = 0.0,
    P_trend_arr:  Optional[np.ndarray] = None,
    p_meta_arr:   Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Vectorized overlay — same math as QuantOverlay.step(), bar by bar.

    Runs a fresh QuantOverlay in a loop so scalar and vectorized paths share
    the SAME step functions and cannot produce different results on the same
    input.  Phase 0.5 adds a formal parity test to enforce this.

    Parameters
    ----------
    s_arr        : 1-D array of raw S-scores (e.g. MTF_Score column).
    T_base       : Base trigger threshold (scalar, same for all bars).
    config       : QuantConfig — defaults to all-OFF (identity).
    sigma_t_arr  : Per-bar conditional σ from GARCH/rolling (None → zeros).
    sigma_bar    : Long-run average σ (scalar; None → 0.0 → GARCH inactive).
    P_trend_arr  : Per-bar HMM P(trend) (None → ones → HMM inactive).
    p_meta_arr   : Per-bar Meta win probability (None → ones → Meta inactive).

    Returns
    -------
    dict with keys ``s_hat``, ``T_t``, ``m_vol``, ``regime_factor``,
    ``gate_pass``, ``p_meta_factor`` — each a 1-D numpy array aligned to
    ``s_arr``.
    """
    n = len(s_arr)

    _sigma_t = sigma_t_arr if sigma_t_arr is not None else np.zeros(n, dtype=float)
    _P_trend = P_trend_arr if P_trend_arr is not None else np.ones(n,  dtype=float)
    _p_meta  = p_meta_arr  if p_meta_arr  is not None else np.ones(n,  dtype=float)

    out_s_hat    = np.empty(n, dtype=float)
    out_T_t      = np.empty(n, dtype=float)
    out_m_vol    = np.empty(n, dtype=float)
    out_regime   = np.empty(n, dtype=float)
    out_gate     = np.empty(n, dtype=bool)
    out_p_meta   = np.empty(n, dtype=float)

    overlay = QuantOverlay(config)  # fresh state — matches one backtest run

    for i in range(n):
        r = overlay.step(
            s         = float(s_arr[i]),
            T_base    = T_base,
            sigma_t   = float(_sigma_t[i]),
            sigma_bar = sigma_bar,
            P_trend   = float(_P_trend[i]),
            p_meta    = float(_p_meta[i]),
        )
        out_s_hat[i]  = r.s_hat
        out_T_t[i]    = r.T_t
        out_m_vol[i]  = r.m_vol
        out_regime[i] = r.regime_factor
        out_gate[i]   = r.gate_pass
        out_p_meta[i] = r.p_meta_factor

    return {
        "s_hat":         out_s_hat,
        "T_t":           out_T_t,
        "m_vol":         out_m_vol,
        "regime_factor": out_regime,
        "gate_pass":     out_gate,
        "p_meta_factor": out_p_meta,
    }


# ── Shared vectorized signal detector ─────────────────────────────────────────

def detect_signals_vec(
    df: pd.DataFrame,
    trigger: float,
    entry_mode: str = "MTF Sentiment Crossover",
    config: QuantConfig = QuantConfig(),
    sigma_t_arr: Optional[np.ndarray] = None,
    sigma_bar: float = 0.0,
    P_trend_arr: Optional[np.ndarray] = None,
    p_meta_arr: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Shared vectorized signal detector for visual-backtest and strategy-backtest.

    Applies the quant overlay and threshold conditions to produce per-bar
    ``wants_bull`` / ``wants_bear`` boolean arrays.  No crossover/hysteresis
    state; callers add that on top.

    df columns consumed:
        MTF_Score       required
        ADX_State       optional — all-True when absent
        Gate_Pass_Bull  optional — all-True when absent
        Gate_Pass_Bear  optional — all-True when absent

    Parameters
    ----------
    df          : scored DataFrame (MTF_Score column required).
    trigger     : entry trigger for "MTF Sentiment Crossover" mode.
    entry_mode  : "MTF Sentiment Crossover" or "100% Consensus".
    config      : QuantConfig; defaults to all-OFF → identity pass-through.
    sigma_t_arr : per-bar GARCH/rolling σ (None → zeros → GARCH inactive).
    sigma_bar   : long-run average σ     (0.0  → GARCH inactive).
    P_trend_arr : per-bar HMM P(trend)   (None → ones  → HMM inactive).
    p_meta_arr  : per-bar meta win prob  (None → ones  → Meta inactive).

    Returns
    -------
    (wants_bull, wants_bear) : bool ndarrays, shape (len(df),).
    """
    n = len(df)
    mtf_scores = df["MTF_Score"].values

    adx = df["ADX_State"].values.astype(bool)      if "ADX_State"      in df.columns else np.ones(n, dtype=bool)
    gb  = df["Gate_Pass_Bull"].values.astype(bool) if "Gate_Pass_Bull" in df.columns else np.ones(n, dtype=bool)
    gbe = df["Gate_Pass_Bear"].values.astype(bool) if "Gate_Pass_Bear" in df.columns else np.ones(n, dtype=bool)

    ov = overlay_vec(
        mtf_scores, T_base=trigger, config=config,
        sigma_t_arr=sigma_t_arr, sigma_bar=sigma_bar,
        P_trend_arr=P_trend_arr, p_meta_arr=p_meta_arr,
    )
    s_hat = ov["s_hat"]
    T_t   = ov["T_t"]   # per-bar array; constant when GARCH OFF
    hmm   = ov["gate_pass"]

    if entry_mode == "MTF Sentiment Crossover":
        wants_bull = (s_hat >= T_t)    & adx & gb  & hmm
        wants_bear = (s_hat <= -T_t)   & adx & gbe & hmm
    else:  # 100% Consensus — s_hat >= 100 iff all active direction rules agree
        wants_bull = (s_hat >= 100.0)  & adx & gb  & hmm
        wants_bear = (s_hat <= -100.0) & adx & gbe & hmm

    return wants_bull, wants_bear


# ── Self-test ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    rng = np.random.default_rng(42)
    scores = rng.uniform(-100, 100, 200).astype(float)
    T_base = 60.0

    # 1. All-OFF scalar == identity pass-through
    ov = QuantOverlay()
    for s in scores:
        r = ov.step(s=s, T_base=T_base)
        assert math.isclose(r.s_hat, s),         f"Kalman OFF: s_hat != s ({r.s_hat} vs {s})"
        assert math.isclose(r.T_t, T_base),       f"GARCH OFF: T_t != T_base"
        assert math.isclose(r.m_vol, 1.0),        "GARCH sizing OFF: m_vol != 1.0"
        assert math.isclose(r.regime_factor, 1.0), "HMM OFF: regime_factor != 1.0"
        assert r.gate_pass,                        "HMM OFF: gate_pass != True"
        assert math.isclose(r.p_meta_factor, 1.0), "Meta OFF: p_meta_factor != 1.0"

    # 2. All-OFF vectorized == identity
    res = overlay_vec(scores, T_base=T_base)
    assert np.allclose(res["s_hat"], scores),     "vec: s_hat != scores"
    assert np.allclose(res["T_t"],   T_base),     "vec: T_t != T_base"
    assert np.allclose(res["m_vol"], 1.0),        "vec: m_vol != 1.0"
    assert np.allclose(res["regime_factor"], 1.0), "vec: regime_factor != 1.0"
    assert res["gate_pass"].all(),                 "vec: gate_pass not all True"
    assert np.allclose(res["p_meta_factor"], 1.0), "vec: p_meta_factor != 1.0"

    # 3. Scalar–vectorized parity (all-OFF, trivially true; extended in Phase 0.5)
    ov2 = QuantOverlay()
    for i, s in enumerate(scores):
        r = ov2.step(s=s, T_base=T_base)
        assert math.isclose(r.s_hat, res["s_hat"][i]), f"parity: s_hat mismatch at bar {i}"
        assert math.isclose(r.T_t,   res["T_t"][i]),   f"parity: T_t mismatch at bar {i}"

    # 4. Kalman ON: Ŝ must be a smoothed version of the input (not equal, but finite)
    cfg_kal = QuantConfig(use_kalman=True, kalman_Q=1e-3, kalman_R=1e-1)
    ov3 = QuantOverlay(cfg_kal)
    for s in scores:
        r = ov3.step(s=s, T_base=T_base)
        assert math.isfinite(r.s_hat), f"Kalman ON: s_hat not finite for s={s}"

    # 5. GARCH ON: T_t and m_vol within clamped bounds
    cfg_g = QuantConfig(use_garch_threshold=True, use_garch_sizing=True)
    r_g = QuantOverlay(cfg_g).step(s=50.0, T_base=60.0, sigma_t=2.0, sigma_bar=1.0)
    assert r_g.T_t >= 60.0 * cfg_g.garch_T_min_factor, "GARCH: T_t below min"
    assert r_g.T_t <= 60.0 * cfg_g.garch_T_max_factor, "GARCH: T_t above max"
    assert cfg_g.garch_m_vol_min <= r_g.m_vol <= cfg_g.garch_m_vol_max, "GARCH: m_vol out of range"

    # 6. HMM ON: gate blocks when P_trend < tau
    cfg_h = QuantConfig(use_hmm=True, hmm_tau=0.6)
    r_pass  = QuantOverlay(cfg_h).step(s=50.0, T_base=60.0, P_trend=0.8)
    r_block = QuantOverlay(cfg_h).step(s=50.0, T_base=60.0, P_trend=0.3)
    assert r_pass.gate_pass,  "HMM: gate should pass for P_trend=0.8 >= tau=0.6"
    assert not r_block.gate_pass, "HMM: gate should block for P_trend=0.3 < tau=0.6"

    # 7. Meta ON: f(p) calibration
    cfg_m = QuantConfig(use_meta=True, meta_p0=0.5)
    r_full = QuantOverlay(cfg_m).step(s=50.0, T_base=60.0, p_meta=1.0)
    r_zero = QuantOverlay(cfg_m).step(s=50.0, T_base=60.0, p_meta=0.0)
    r_half = QuantOverlay(cfg_m).step(s=50.0, T_base=60.0, p_meta=0.75)
    assert math.isclose(r_full.p_meta_factor, 1.0), "Meta: p=1.0 should give factor 1.0"
    assert math.isclose(r_zero.p_meta_factor, 0.0), "Meta: p=0.0 should give factor 0.0"
    assert math.isclose(r_half.p_meta_factor, 0.5), "Meta: p=0.75 with p0=0.5 → 0.5"

    print("quant_overlay self-test: OK")
    sys.exit(0)
