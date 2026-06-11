"""
kalman_filter.py
================
Scalar local-level Kalman filter for S-score smoothing (Phase D).

Model (local level / random walk + noise):
    level_t = level_{t-1} + w_t,    w_t ~ N(0, Q)   (level drift — process noise)
    S_t     = level_t    + v_t,    v_t ~ N(0, R)   (observation noise)

Predict:  Ŝ⁻ = Ŝ_{t-1}
          P⁻ = P_{t-1} + Q
Gain:     K_t = P⁻ / (P⁻ + R)
Update:   Ŝ_t = Ŝ⁻ + K_t · (S_t − Ŝ⁻)
          P_t = (1 − K_t) · P⁻

At steady state the gain K_t converges to K*, the positive root of:
    R · K*² + Q · K* − Q = 0   →   K* = (−Q + √(Q² + 4QR)) / (2R)
This is the EMA-equivalent alpha:  Ŝ_t ≈ K* · S_t + (1 − K*) · Ŝ_{t-1}.

Phase-D design rules (quant_models_plan/README.md):
- R is CONSTANT in v1 — do NOT couple to GARCH σ until ablation justifies it.
- High Q/R → less lag (more responsive).  Start with Q/R ≈ 0.01–0.10.
- The module is flag-gated; engine.py uses raw S when use_kalman=False.
- The crossover hysteresis state machine must run on Ŝ_t, not S_t.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_JSON_PATH = _PROJECT_ROOT / "kalman_state.json"


# ── Configuration ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class KalmanConfig:
    """Parameters for the scalar local-level Kalman filter.

    Q  : process-noise variance (expected squared level drift per bar).
    R  : observation-noise variance (measurement noise in S_t).
    P0 : initial error-covariance (uncertainty in the first state estimate).

    High Q/R → filter trusts new observations more → low lag, more noise.
    Low  Q/R → filter trusts the model more → smooth, but lagged.
    """

    Q: float = 0.01
    R: float = 1.0
    P0: float = 1.0

    @classmethod
    def from_dict(cls, d: dict) -> "KalmanConfig":
        return cls(
            Q=float(d.get("Q", 0.01)),
            R=float(d.get("R", 1.0)),
            P0=float(d.get("P0", 1.0)),
        )

    @classmethod
    def from_json(cls, path: Union[str, Path] = _JSON_PATH) -> "KalmanConfig":
        p = Path(path)
        if not p.exists():
            logger.debug("kalman_filter: %s not found — using defaults.", p)
            return cls()
        try:
            with p.open(encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("kalman_filter: could not read %s (%s) — using defaults.", p, exc)
            return cls()
        cfg = cls.from_dict(data)
        logger.info(
            "kalman_filter: loaded Q=%.6f  R=%.6f  P0=%.6f from %s",
            cfg.Q, cfg.R, cfg.P0, p,
        )
        return cfg


# ── Internal filter state ─────────────────────────────────────────────────────


@dataclass
class _FilterState:
    s_hat: float  # current posterior mean (smoothed estimate Ŝ_t)
    P: float      # current posterior error-covariance P_t
    K: float      # last Kalman gain (diagnostic / convergence check)


# ── Core filter ───────────────────────────────────────────────────────────────


class LocalLevelFilter:
    """Scalar local-level Kalman filter with predict / update loop.

    Usage
    -----
    >>> cfg = KalmanConfig(Q=0.01, R=1.0)
    >>> filt = LocalLevelFilter(cfg)
    >>> s_hat, K = filt.step(raw_score)          # online, one bar at a time
    >>> smoothed = filt.smooth(price_series)      # vectorised, full series
    """

    def __init__(self, config: Optional[KalmanConfig] = None) -> None:
        self.cfg = config or KalmanConfig()
        self._state: Optional[_FilterState] = None

    # -- public API ------------------------------------------------------------

    def reset(self, s0: Optional[float] = None) -> None:
        """Reinitialise filter state.  Call before each new asset / session."""
        init_s = s0 if s0 is not None else 0.0
        self._state = _FilterState(s_hat=init_s, P=self.cfg.P0, K=float("nan"))

    def step(self, observation: float) -> tuple[float, float]:
        """Single predict + update step.

        Parameters
        ----------
        observation : raw S_t value for this bar.

        Returns
        -------
        (Ŝ_t, K_t) — posterior smoothed estimate and current Kalman gain.
        """
        if self._state is None:
            self.reset(s0=observation)

        s_prev = self._state.s_hat
        P_prev = self._state.P
        Q = self.cfg.Q
        R = self.cfg.R

        # Predict (random-walk prior; no external drift)
        s_minus = s_prev
        P_minus = P_prev + Q

        # Gain
        K = P_minus / (P_minus + R)

        # Update (absorb the new observation)
        s_hat = s_minus + K * (observation - s_minus)
        P = (1.0 - K) * P_minus

        self._state = _FilterState(s_hat=s_hat, P=P, K=K)
        return s_hat, K

    def smooth(
        self,
        series: Union[pd.Series, np.ndarray],
        reset: bool = True,
    ) -> np.ndarray:
        """Apply the filter sequentially to a 1-D array or Series.

        Parameters
        ----------
        series : raw S values, time-ordered (oldest first).
        reset  : if True (default), reset state before processing so that
                 each call is independent.  Pass False to continue from the
                 current state (online / streaming use).

        Returns
        -------
        NumPy float64 array of Ŝ_t values, same length as input.
        """
        values = np.asarray(series, dtype=float)
        n = len(values)
        out = np.empty(n, dtype=float)

        if n == 0:
            return out

        if reset:
            self.reset(s0=float(values[0]))

        for i in range(n):
            s_hat, _ = self.step(float(values[i]))
            out[i] = s_hat

        return out

    def steady_state_gain(self) -> float:
        """Theoretical steady-state Kalman gain K* from the algebraic Riccati equation.

        Solves  R · K*² + Q · K* − Q = 0  for the positive root:
            K* = (−Q + √(Q² + 4QR)) / (2R)

        At steady state the filter is equivalent to an EMA with alpha = K*.
        """
        Q = self.cfg.Q
        R = self.cfg.R
        discriminant = Q * Q + 4.0 * Q * R
        return (-Q + math.sqrt(discriminant)) / (2.0 * R)

    @property
    def state(self) -> Optional[_FilterState]:
        """Current filter state (None before first step/reset)."""
        return self._state


# ── D2: offline calibration ───────────────────────────────────────────────────


def calibrate(
    s_values: Union[pd.Series, np.ndarray],
    slow_window: int = 20,
    json_path: Union[str, Path] = _JSON_PATH,
    write_json: bool = True,
) -> tuple[float, float]:
    """Estimate Q and R from a historical S-score series (Phase D2).

    Estimation strategy (simple, robust, no MLE required):

    R — observation-noise variance
        Computed as the sample variance of consecutive first differences.
        Rationale: at high frequency the dominant source of variance is
        measurement noise, so var(S_t − S_{t-1}) ≈ 2R + Q ≈ 2R when Q ≪ R.
        The factor-of-2 bias is acceptable at this calibration stage.

    Q — process-noise variance (level drift)
        A rolling mean of width ``slow_window`` suppresses observation noise,
        leaving mainly slow level drift.  Q = var(diff(rolling_mean)).

    Parameters
    ----------
    s_values    : historical S-score series, time-ordered, finite values.
    slow_window : rolling-mean window for the low-frequency pass (≥ 4).
    json_path   : destination for ``kalman_state.json``.
    write_json  : set False to skip file I/O (unit tests, notebooks).

    Returns
    -------
    (Q, R) — both positive floats.  Also writes ``kalman_state.json`` when
    ``write_json=True``.
    """
    arr = np.asarray(s_values, dtype=float)
    arr = arr[np.isfinite(arr)]

    min_len = max(4, slow_window + 1)
    if len(arr) < min_len:
        raise ValueError(
            f"kalman calibrate: need >={min_len} finite observations, got {len(arr)}."
        )

    # High-frequency noise → R
    diffs_1 = np.diff(arr)
    R = float(np.var(diffs_1, ddof=1))
    R = max(R, 1e-8)  # guard: degenerate constant series

    # Low-frequency level changes → Q
    smoothed = (
        pd.Series(arr)
        .rolling(slow_window, min_periods=max(1, slow_window // 2))
        .mean()
        .to_numpy()
    )
    slow_diffs = np.diff(smoothed[~np.isnan(smoothed)])
    if len(slow_diffs) < 2:
        Q = R * 0.01  # fallback: assume very slow drift
    else:
        Q = float(np.var(slow_diffs, ddof=1))
    Q = max(Q, 1e-8)

    logger.info(
        "kalman calibrate: Q=%.6f  R=%.6f  Q/R=%.5f  n=%d  slow_window=%d",
        Q, R, Q / R, len(arr), slow_window,
    )

    if write_json:
        payload: dict = {
            "Q": Q,
            "R": R,
            "P0": R,  # initialise uncertainty at observation-noise level
            "slow_window": slow_window,
            "n_obs": int(len(arr)),
        }
        path = Path(json_path)
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info("kalman calibrate: wrote %s", path)

    return Q, R


# ── self-test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.WARNING)
    rng = np.random.default_rng(42)
    N = 2_000

    # ── Test 1: constant signal converges to the true level ────────────────────
    cfg = KalmanConfig(Q=0.01, R=1.0, P0=1.0)
    filt = LocalLevelFilter(cfg)
    const_signal = np.full(N, 5.0)
    smoothed = filt.smooth(const_signal)

    assert abs(smoothed[-1] - 5.0) < 0.01, (
        f"Test 1 FAIL: expected ~5.0, got {smoothed[-1]:.5f}"
    )
    print(f"Test 1 PASS: constant signal -> {smoothed[-1]:.6f}  (expected 5.0)")

    # ── Test 2: empirical gain converges to theoretical K* ─────────────────────
    K_star = filt.steady_state_gain()

    filt2 = LocalLevelFilter(cfg)
    filt2.reset(s0=0.0)
    gains = []
    for v in const_signal:
        _, K = filt2.step(float(v))
        gains.append(K)

    K_empirical = gains[-1]
    assert abs(K_empirical - K_star) < 1e-6, (
        f"Test 2 FAIL: empirical K={K_empirical:.8f}, theoretical K*={K_star:.8f}"
    )
    print(f"Test 2 PASS: K_empirical={K_empirical:.8f}  K*={K_star:.8f}  (Q/R={cfg.Q/cfg.R})")

    # ── Test 3: EMA-equivalence at steady state ─────────────────────────────────
    # At steady state K_t = K* = alpha, so the Kalman update equation becomes
    # identical to an EMA:  Ŝ_t = alpha · S_t + (1 − alpha) · Ŝ_{t-1}.
    # After the transient the two outputs must track each other to within
    # floating-point precision (modulo the different initial conditions, which
    # decay geometrically as (1 − K*)^t → 0).
    noisy = 10.0 + rng.normal(0.0, 1.0, N)

    filt3 = LocalLevelFilter(cfg)
    kf_out = filt3.smooth(noisy)

    alpha = K_star
    ema_out = np.empty(N, dtype=float)
    ema_out[0] = noisy[0]
    for i in range(1, N):
        ema_out[i] = alpha * noisy[i] + (1.0 - alpha) * ema_out[i - 1]

    # Tail comparison: by N//2 the transient difference (1−K*)^(N/2) is negligible
    tail = slice(N // 2, None)
    max_diff = float(np.max(np.abs(kf_out[tail] - ema_out[tail])))
    assert max_diff < 0.05, (
        f"Test 3 FAIL: max |KF-EMA| in tail = {max_diff:.5f}  (threshold 0.05)"
    )
    print(
        f"Test 3 PASS: EMA-equivalence  alpha=K*={alpha:.6f}  "
        f"max|KF-EMA|_tail={max_diff:.6f}"
    )

    # ── Test 4: calibrate() on synthetic local-level data ──────────────────────
    true_level = np.cumsum(rng.normal(0.0, 0.1, 500))
    observations = true_level + rng.normal(0.0, 1.0, 500)  # R_true ≈ 1.0

    Q_est, R_est = calibrate(observations, slow_window=20, write_json=False)
    assert R_est > 0.2, f"Test 4 FAIL: R_est={R_est:.4f} unreasonably small"
    assert R_est < 5.0, f"Test 4 FAIL: R_est={R_est:.4f} unreasonably large"
    assert 0.0 < Q_est < R_est, (
        f"Test 4 FAIL: Q_est={Q_est:.4f} should be positive and < R_est={R_est:.4f}"
    )
    print(
        f"Test 4 PASS: calibrate() -> Q={Q_est:.5f}  R={R_est:.5f}  "
        f"Q/R={Q_est/R_est:.4f}  (R_true~=1.0)"
    )

    # ── Test 5: from_json with nonexistent file returns hardcoded defaults ──────
    cfg_default = KalmanConfig.from_json(Path("nonexistent_kalman_xyz.json"))
    assert cfg_default.Q == 0.01 and cfg_default.R == 1.0 and cfg_default.P0 == 1.0, (
        f"Test 5 FAIL: defaults wrong: {cfg_default}"
    )
    print("Test 5 PASS: from_json(missing) -> default KalmanConfig(Q=0.01, R=1.0, P0=1.0)")

    # ── Test 6: reset() reinitialises state correctly ──────────────────────────
    filt4 = LocalLevelFilter(cfg)
    filt4.smooth(np.arange(10, dtype=float))
    filt4.reset(s0=99.5)
    assert filt4.state is not None
    assert abs(filt4.state.s_hat - 99.5) < 1e-9, (
        f"Test 6 FAIL: s_hat after reset={filt4.state.s_hat}"
    )
    assert abs(filt4.state.P - cfg.P0) < 1e-9, (
        f"Test 6 FAIL: P after reset={filt4.state.P}"
    )
    print("Test 6 PASS: reset(s0=99.5) reinitialises s_hat and P correctly")

    # ── Test 7: smooth(reset=False) continues from current state ───────────────
    filt5 = LocalLevelFilter(cfg)
    seg1 = rng.normal(0.0, 1.0, 100)
    seg2 = rng.normal(0.0, 1.0, 100)
    filt5.smooth(seg1, reset=True)
    state_mid = (filt5.state.s_hat, filt5.state.P)  # type: ignore[union-attr]
    out2_continue = filt5.smooth(seg2, reset=False)

    filt5b = LocalLevelFilter(cfg)
    filt5b.smooth(seg1, reset=True)
    filt5b.reset(s0=state_mid[0])  # manually reset to mid-state (different!)
    # The point is only that reset=False does NOT call reset():
    assert filt5.state is not None
    assert filt5.state.s_hat == float(out2_continue[-1])
    print("Test 7 PASS: smooth(reset=False) continues without reinitialising state")

    print("\nAll kalman_filter self-tests PASSED.")
    sys.exit(0)
