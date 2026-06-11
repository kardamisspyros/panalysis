"""
vol_targeting.py
================
Volatility-Targeting position sizer (standalone).

Given a pandas DataFrame of historical prices, estimate the current
per-period return volatility and convert it into a ``position_size_multiplier``
using inverse-volatility scaling (size ∝ 1/σ_t). Higher volatility → smaller
size; dead-quiet trends → larger size.

This module DOES NOT touch the entry logic or the S-score. It is a pure,
read-only sizing helper: in → DataFrame, out → a single float multiplier.

Volatility estimate
-------------------
1. Primary  : GARCH(1,1) conditional-volatility one-step forecast via the
              ``arch`` library (volatility clustering aware).
2. Fallback : rolling sample standard deviation of returns — used whenever
              ``arch`` is unavailable, the fit fails to converge, or there are
              too few observations.

Both paths return volatility in the SAME unit (percent of price per bar), so
the target/current ratio in :func:`calculate_target_size` is unit-invariant.

Architecture note (CLAUDE.md Hard Rule 1)
-----------------------------------------
The constitution places statistical *fitting* (GARCH) in the R layer
(``rugarch``). This module keeps the boundary open: the deterministic sizing
function :func:`calculate_target_size` accepts an already-computed
``current_volatility`` scalar, so the GARCH fit can later be moved to R
(``garch_state.json``) and this module fed the R-produced σ_t with no API
change. The in-Python ``arch`` path is provided as a self-contained default /
research fallback.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

VolMethod = Literal["garch", "rolling_std", "fallback_neutral"]


# ── Configuration ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class VolTargetConfig:
    """Parameters for the volatility-targeting sizer.

    ``target_volatility`` is the per-bar return volatility (in percent) at which
    the multiplier equals 1.0. It sets the "neutral" risk level: realised vol
    above it shrinks the position, below it grows it.
    """

    target_volatility: float = 1.0     # neutral per-bar vol, in percent (1.0 = 1%)
    min_multiplier:    float = 0.1     # floor — extreme chop / high volatility
    max_multiplier:    float = 2.0     # ceiling — dead-quiet trends / low volatility

    price_col:         str   = "Close"
    rolling_window:    int   = 30      # bars for the rolling-std fallback
    min_obs_for_garch: int   = 100     # need at least this many returns to fit GARCH
    use_garch:         bool   = True   # set False to force the rolling-std path


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class VolEstimate:
    """Outcome of a single sizing evaluation."""

    volatility: float                  # estimated per-bar vol, percent
    multiplier: float                  # position_size_multiplier, in [min, max]
    method:     VolMethod              # which path produced the estimate
    n_obs:      int                    # number of return observations used


# ── Core deterministic sizing function ────────────────────────────────────────

def calculate_target_size(
    current_volatility: float,
    target_volatility:  float,
    min_multiplier:     float = 0.1,
    max_multiplier:     float = 2.0,
) -> float:
    """Inverse-volatility position-size multiplier, clamped to [min, max].

    multiplier = clamp(target_volatility / current_volatility, min, max)

    Parameters
    ----------
    current_volatility
        Estimated current per-period volatility (same unit as target).
    target_volatility
        Volatility level at which the multiplier is 1.0.
    min_multiplier, max_multiplier
        Hard clamp bounds (defaults 0.1 / 2.0).

    Behaviour at the edges
    ----------------------
    - current ≈ 0 (dead quiet)      → ratio explodes → clamped to ``max_multiplier``.
    - current invalid / non-finite  → conservative ``min_multiplier`` (size down).
    - target invalid / non-positive → ``min_multiplier`` (cannot scale safely).
    """
    if not math.isfinite(current_volatility) or not math.isfinite(target_volatility):
        return min_multiplier
    if target_volatility <= 0.0:
        return min_multiplier
    if current_volatility <= 0.0:
        # No measurable volatility → maximum size, but still capped.
        return max_multiplier

    raw = target_volatility / current_volatility
    return float(min(max(raw, min_multiplier), max_multiplier))


# ── Volatility-targeting sizer ────────────────────────────────────────────────

class VolatilityTargetSizer:
    """Estimate volatility from prices and emit a position-size multiplier."""

    def __init__(self, config: Optional[VolTargetConfig] = None) -> None:
        self.cfg = config or VolTargetConfig()

    # -- public API ------------------------------------------------------------

    def position_size_multiplier(self, df: pd.DataFrame) -> float:
        """Convenience wrapper: DataFrame → multiplier (float only)."""
        return self.estimate(df).multiplier

    def estimate(self, df: pd.DataFrame) -> VolEstimate:
        """Full evaluation: estimate volatility, then convert to a multiplier."""
        returns = self._returns_pct(df)
        n = int(returns.shape[0])

        if n < 2:
            logger.warning("vol_targeting: <2 return observations — neutral multiplier.")
            return VolEstimate(volatility=float("nan"), multiplier=1.0,
                               method="fallback_neutral", n_obs=n)

        vol, method = self._estimate_volatility(returns)
        mult = calculate_target_size(
            current_volatility=vol,
            target_volatility=self.cfg.target_volatility,
            min_multiplier=self.cfg.min_multiplier,
            max_multiplier=self.cfg.max_multiplier,
        )
        logger.debug("vol_targeting: σ=%.4f%% method=%s n=%d → ×%.3f",
                     vol, method, n, mult)
        return VolEstimate(volatility=vol, multiplier=mult, method=method, n_obs=n)

    # -- internals -------------------------------------------------------------

    def _returns_pct(self, df: pd.DataFrame) -> pd.Series:
        """Percent simple returns (×100) from the configured price column."""
        col = self.cfg.price_col
        if col not in df.columns:
            raise KeyError(
                f"vol_targeting: price column '{col}' not in DataFrame "
                f"(have: {list(df.columns)})."
            )
        prices = pd.to_numeric(df[col], errors="coerce")
        return (prices.pct_change() * 100.0).replace([np.inf, -np.inf], np.nan).dropna()

    def _estimate_volatility(self, returns: pd.Series) -> tuple[float, VolMethod]:
        """Return (per-bar vol in percent, method). GARCH first, else rolling std."""
        if self.cfg.use_garch and returns.shape[0] >= self.cfg.min_obs_for_garch:
            garch_vol = self._garch_vol(returns)
            if garch_vol is not None and math.isfinite(garch_vol) and garch_vol > 0:
                return garch_vol, "garch"
            logger.info("vol_targeting: GARCH unavailable/invalid — using rolling std.")

        return self._rolling_vol(returns), "rolling_std"

    def _garch_vol(self, returns: pd.Series) -> Optional[float]:
        """One-step-ahead GARCH(1,1) conditional volatility (percent), or None.

        Imported lazily so the module works even when ``arch`` is not installed.
        Any fit/forecast failure is swallowed and signals the rolling fallback.
        """
        try:
            from arch import arch_model
        except ImportError:
            logger.info("vol_targeting: 'arch' not installed — rolling-std fallback.")
            return None

        try:
            model = arch_model(returns.to_numpy(), mean="Constant",
                               vol="GARCH", p=1, q=1, dist="normal", rescale=False)
            res = model.fit(disp="off", show_warning=False)
            forecast = res.forecast(horizon=1, reindex=False)
            variance_next = float(np.asarray(forecast.variance)[-1, 0])
            if not math.isfinite(variance_next) or variance_next <= 0:
                return None
            return math.sqrt(variance_next)
        except Exception as exc:  # convergence / numerical / version issues → fallback
            logger.warning("vol_targeting: GARCH fit failed (%s) — rolling-std fallback.", exc)
            return None

    def _rolling_vol(self, returns: pd.Series) -> float:
        """Sample std of the most recent ``rolling_window`` returns (percent)."""
        window = min(self.cfg.rolling_window, returns.shape[0])
        sigma = float(returns.tail(window).std(ddof=1))
        return sigma if math.isfinite(sigma) else float("nan")


# ── self-test (no arch required) ──────────────────────────────────────────────

if __name__ == "__main__":
    # 1. Pure function: the clamp behaviour.
    assert calculate_target_size(1.0, 1.0) == 1.0
    assert calculate_target_size(4.0, 1.0) == 0.25          # high vol → smaller
    assert calculate_target_size(0.1, 1.0) == 2.0           # low vol → capped ceiling
    assert calculate_target_size(100.0, 1.0) == 0.1         # extreme chop → floor
    assert calculate_target_size(0.0, 1.0) == 2.0           # dead quiet → ceiling
    assert calculate_target_size(float("nan"), 1.0) == 0.1  # invalid → conservative floor
    assert calculate_target_size(1.0, 0.0) == 0.1           # bad target → floor

    # 2. End-to-end on synthetic prices (GARCH if arch present, else rolling std).
    rng = np.random.default_rng(7)
    quiet = 100 * np.cumprod(1 + rng.normal(0, 0.002, 400))   # low vol
    choppy = 100 * np.cumprod(1 + rng.normal(0, 0.03, 400))    # high vol

    sizer = VolatilityTargetSizer(VolTargetConfig(target_volatility=1.0))
    q = sizer.estimate(pd.DataFrame({"Close": quiet}))
    c = sizer.estimate(pd.DataFrame({"Close": choppy}))

    assert 0.1 <= q.multiplier <= 2.0
    assert 0.1 <= c.multiplier <= 2.0
    assert q.multiplier > c.multiplier, "quiet regime must size larger than choppy"

    print(f"quiet : vol={q.volatility:.3f}% method={q.method} -> x{q.multiplier:.3f}")
    print(f"choppy: vol={c.volatility:.3f}% method={c.method} -> x{c.multiplier:.3f}")
    print("vol_targeting self-test: OK")
