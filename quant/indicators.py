"""
indicators.py
=============
Provides the IndicatorFactory class which adds technical indicators
(RSI, SMA_Direction, EMA, MACD, CCI, ADX family, PSAR, RSI_Bounce) to a price DataFrame on demand.

Design rules:
  - Each indicator is computed only once per DataFrame (cached via column presence check).
  - The DataFrame is modified in-place and returned together with the new column name,
    so callers can chain calls without re-fetching data.
  - All indicator formulas use Wilder's Smoothing (RMA / EWM alpha=1/period)
    to match TradingView's default output.
"""

import logging

import pandas as pd
import numpy as np

logger = logging.getLogger("QuantBot.Indicators")


# ---------------------------------------------------------------------------
# Module-level helpers (shared by multiple indicators)
# ---------------------------------------------------------------------------

def _parse_params(param_str: str, defaults: list) -> list:
    """
    Parse a comma-separated parameter string into a list of floats.
    Falls back to *defaults* if the string is empty, "default", or malformed.

    Example:  _parse_params("12,26,9", [12, 26, 9])  →  [12.0, 26.0, 9.0]
    """
    if not param_str or str(param_str).strip() in ("", "default"):
        return defaults
    try:
        parts = [float(x.strip()) for x in str(param_str).split(",")]
        # Pad with defaults if fewer values supplied than expected
        while len(parts) < len(defaults):
            parts.append(defaults[len(parts)])
        return parts
    except (ValueError, TypeError):
        return defaults


def _rma(series: pd.Series, length: int) -> pd.Series:
    """
    Wilder's Smoothing (RMA).
    Equivalent to an EMA with alpha = 1/length, no bias correction.
    This is the standard used by TradingView for RSI, ADX, etc.
    """
    return series.ewm(alpha=1 / length, adjust=False).mean()


# ---------------------------------------------------------------------------
# StochRSI composite signal (standalone, also used by IndicatorFactory)
# ---------------------------------------------------------------------------

def _stochrsi_core(
    pct_k: "pd.Series",
    pct_d: "pd.Series",
    upper_band: float = 80.0,
    lower_band: float = 20.0,
) -> tuple:
    """
    Compute the two-component Stochastic composite signal.

    Component 1 — Continuous state (+1 / -1 / 0):
      +1 on every candle where %K > %D
      -1 on every candle where %K < %D
       0 when %K == %D

    Component 2 — Zone & Priority (strict priority, +1 / -1 / 0):
      Gatekeeper: if lower_band <= %K <= upper_band → 0 (ignore %D)
      Otherwise:  +1 if %D > upper_band
                 -1 if %D < lower_band
                  0 if %D is still in the middle band

    Final signal = Component 1 + Component 2  (range: -2 to +2)

    Returns (pct_k, pct_d, signal) as pd.Series with the same index.
    """
    # Component 1: continuous K/D regime (holds state every candle)
    comp1 = np.where(pct_k > pct_d, 1, np.where(pct_k < pct_d, -1, 0)).astype(float)

    # Component 2: zone bonus based on K position
    comp2 = np.where(pct_k > upper_band, 1,
            np.where(pct_k < lower_band, -1, 0)).astype(float)

    signal = pd.Series(comp1 + comp2, index=pct_k.index)
    return pct_k, pct_d, signal


def stochrsi_signal(
    df: pd.DataFrame,
    k_period: int = 14,
    d_period: int = 3,
    upper_band: float = 80.0,
    lower_band: float = 20.0,
) -> tuple:
    """
    Standalone entry point.  Accepts a price DataFrame with columns
    High / Low / Close and returns (pct_k, pct_d, signal).

    Parameters
    ----------
    df          : DataFrame with High, Low, Close columns
    k_period    : look-back window for raw %K  (default 14)
    d_period    : SMA period for %D smoothing   (default 3)
    upper_band  : overbought threshold          (default 80)
    lower_band  : oversold threshold            (default 20)

    Returns
    -------
    pct_k  : pd.Series — raw Stochastic %K (0–100)
    pct_d  : pd.Series — smoothed %D (SMA of %K)
    signal : pd.Series — composite score ranging from -2 to +2
    """
    lowest_low   = df["Low"].rolling(window=k_period).min()
    highest_high = df["High"].rolling(window=k_period).max()
    denom        = (highest_high - lowest_low).replace(0, 1e-5)
    pct_k        = 100 * (df["Close"] - lowest_low) / denom
    pct_d        = pct_k.rolling(window=d_period).mean()
    return _stochrsi_core(pct_k, pct_d, upper_band, lower_band)


# ---------------------------------------------------------------------------
# Main factory
# ---------------------------------------------------------------------------

class IndicatorFactory:
    """
    Static factory that computes technical indicators and attaches them
    as new columns on a price DataFrame.

    Usage:
        df, col = IndicatorFactory.add_indicators(df, "RSI", "14")
        rsi_values = df[col]
    """

    @staticmethod
    def add_indicators(df: pd.DataFrame,
                       indicator_name: str,
                       param_str: str = "",
                       source: str = "Close") -> tuple:
        """
        Compute *indicator_name* with *param_str* parameters and attach
        the result as a new column on *df*.

        *source* controls which candle field is used as the price series:
        Close (default), Open, High, Low, HL2, HLC3, OHLC4.

        Returns (df, column_name).  If *df* is empty the call is a no-op.
        """
        if df.empty:
            return df, indicator_name

        # Derive the price series for this source
        _src = source if source else "Close"
        if _src == "HL2":
            _price = (df["High"] + df["Low"]) / 2
        elif _src == "HLC3":
            _price = (df["High"] + df["Low"] + df["Close"]) / 3
        elif _src == "OHLC4":
            _price = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4
        elif _src in ("Open", "High", "Low"):
            _price = df[_src]
        else:
            _price = df["Close"]
            _src = "Close"

        # Suffix appended to column names when source != Close
        _src_suffix = f"_{_src}" if _src != "Close" else ""

        col_name = indicator_name   # default; overwritten below

        # ── RSI ──────────────────────────────────────────────────────────────
        if indicator_name == "RSI":
            period   = int(_parse_params(param_str, [14])[0])
            col_name = f"RSI_{period}{_src_suffix}"
            if col_name not in df.columns:
                delta    = _price.diff()
                gain     = _rma(delta.where(delta > 0, 0.0), period)
                loss     = _rma((-delta).where(delta < 0, 0.0), period)
                rs       = gain / loss.replace(0, 1e-5)
                df[col_name] = 100 - (100 / (1 + rs))

        # ── SMA_Direction — price vs SMA direction (+1 bull / -1 bear / 0 neutral) ──
        elif indicator_name == "SMA_Direction":
            period   = int(_parse_params(param_str, [20])[0])
            col_name = f"SMA_Direction_{period}{_src_suffix}"
            if col_name not in df.columns:
                sma = _price.rolling(window=period).mean()
                df[col_name] = np.where(_price > sma, 1,
                               np.where(_price < sma, -1, 0)).astype(float)

        # ── EMA_Direction — price vs EMA direction (+1 bull / -1 bear / 0 neutral) ──
        elif indicator_name == "EMA_Direction":
            period   = int(_parse_params(param_str, [20])[0])
            col_name = f"EMA_Direction_{period}{_src_suffix}"
            if col_name not in df.columns:
                ema = _price.ewm(span=period, adjust=False).mean()
                df[col_name] = np.where(_price > ema, 1,
                               np.where(_price < ema, -1, 0)).astype(float)

        # ── EMA ──────────────────────────────────────────────────────────────
        elif indicator_name == "EMA":
            period   = int(_parse_params(param_str, [20])[0])
            col_name = f"EMA_{period}{_src_suffix}"
            if col_name not in df.columns:
                df[col_name] = _price.ewm(span=period, adjust=False).mean()

        # ── MACD / MACD Histogram ─────────────────────────────────────────────
        elif indicator_name in ("MACD", "MACD_Hist"):
            params           = _parse_params(param_str, [12, 26, 9])
            fast, slow, sig  = int(params[0]), int(params[1]), int(params[2])
            base_name        = f"MACD_{fast}_{slow}_{sig}{_src_suffix}"
            hist_name        = f"MACD_Hist_{fast}_{slow}_{sig}{_src_suffix}"
            signal_name      = f"MACD_Signal_{fast}_{slow}_{sig}{_src_suffix}"

            if base_name not in df.columns:
                ema_fast      = _price.ewm(span=fast, adjust=False).mean()
                ema_slow      = _price.ewm(span=slow, adjust=False).mean()
                df[base_name]   = ema_fast - ema_slow
                df[signal_name] = df[base_name].ewm(span=sig, adjust=False).mean()
                df[hist_name]   = df[base_name] - df[signal_name]

            col_name = base_name if indicator_name == "MACD" else hist_name

        # ── CCI ───────────────────────────────────────────────────────────────
        elif indicator_name == "CCI":
            period   = int(_parse_params(param_str, [20])[0])
            col_name = f"CCI_{period}"
            if col_name not in df.columns:
                typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
                sma_tp        = typical_price.rolling(window=period).mean()
                # Mean absolute deviation — rolling apply is unavoidable here
                mad           = typical_price.rolling(window=period).apply(
                    lambda x: np.abs(x - x.mean()).mean(), raw=True)
                df[col_name]  = (typical_price - sma_tp) / (0.015 * mad)

        # ── ADX / DI+ / DI- / DI_Diff ────────────────────────────────────────
        elif indicator_name in ("ADX", "DI_plus", "DI_minus", "DI_Diff"):
            period       = int(_parse_params(param_str, [14])[0])
            adx_col      = f"ADX_{period}"
            di_plus_col  = f"DI_plus_{period}"
            di_minus_col = f"DI_minus_{period}"
            di_diff_col  = f"DI_Diff_{period}"

            if adx_col not in df.columns:
                # True Range components
                df["_tr0"] = (df["High"] - df["Low"]).abs()
                df["_tr1"] = (df["High"] - df["Close"].shift()).abs()
                df["_tr2"] = (df["Low"]  - df["Close"].shift()).abs()
                df["_TR"]  = df[["_tr0", "_tr1", "_tr2"]].max(axis=1)

                high_diff = df["High"] - df["High"].shift()
                low_diff  = df["Low"].shift() - df["Low"]

                df["_plus_dm"]  = np.where(
                    (high_diff > low_diff) & (high_diff > 0), high_diff, 0.0)
                df["_minus_dm"] = np.where(
                    (low_diff > high_diff) & (low_diff > 0),  low_diff,  0.0)

                tr_smooth       = _rma(df["_TR"],       period)
                plus_dm_smooth  = _rma(df["_plus_dm"],  period)
                minus_dm_smooth = _rma(df["_minus_dm"], period)

                df[di_plus_col]  = 100 * plus_dm_smooth  / tr_smooth
                df[di_minus_col] = 100 * minus_dm_smooth / tr_smooth
                df[di_diff_col]  = df[di_plus_col] - df[di_minus_col]

                di_sum = (df[di_plus_col] + df[di_minus_col]).replace(0, 1e-5)
                dx     = 100 * (df[di_plus_col] - df[di_minus_col]).abs() / di_sum
                df[adx_col] = _rma(dx, period)

                # Drop temporary working columns to keep the DataFrame clean
                df.drop(columns=["_tr0", "_tr1", "_tr2", "_TR",
                                  "_plus_dm", "_minus_dm"],
                        inplace=True, errors="ignore")

            col_map  = {"ADX": adx_col, "DI_plus": di_plus_col,
                        "DI_minus": di_minus_col, "DI_Diff": di_diff_col}
            col_name = col_map[indicator_name]

        # ── TrendStrength — raw ADX line as a DIRECTIONAL rule value ─────────
        # Identical numbers to ADX, but the name does NOT start with "ADX",
        # so the engine routes it through the directional bull/bear path
        # instead of the strength gate. Lets a single threshold auto-flip,
        # e.g. "TrendStrength < 15" → BULL, "> 15" → BEAR.
        # NOTE: ADX is direction-agnostic (uses |DI+ − DI−|); this conveys a
        # volatility-regime signal, not a price-direction one.
        elif indicator_name == "TrendStrength":
            period   = int(_parse_params(param_str, [14])[0])
            col_name = f"ADX_{period}"
            if col_name not in df.columns:
                # Reuse the ADX computation (no duplication).
                df, _ = IndicatorFactory.add_indicators(df, "ADX", str(period))

        # ── ADX_Surge — detects a rising ADX (strengthening trend) ───────────
        elif indicator_name == "ADX_Surge":
            # Params: period, lookback window, minimum increase, absolute minimum ADX
            params   = _parse_params(param_str, [14, 10, 5.0, 16.0])
            period   = int(params[0])
            lookback = int(params[1])
            min_inc  = float(params[2])
            abs_min  = float(params[3])
            col_name = f"ADX_Surge_{period}_{lookback}_{min_inc}_{abs_min}"

            if col_name not in df.columns:
                adx_col = f"ADX_{period}"
                if adx_col not in df.columns:
                    # Reuse ADX computation (no duplication)
                    df, _ = IndicatorFactory.add_indicators(df, "ADX", str(period))

                adx             = df[adx_col]
                adx_min_recent  = adx.rolling(window=lookback).min()
                surge           = (adx > abs_min) & ((adx - adx_min_recent) >= min_inc)
                df[col_name]    = np.where(surge, 1, 0)

        # ── ADX_Drop — detects a falling ADX (weakening trend) ───────────────
        elif indicator_name == "ADX_Drop":
            # Params: period, lookback window, minimum decrease, absolute maximum ADX
            params   = _parse_params(param_str, [14, 10, 5.0, 40.0])
            period   = int(params[0])
            lookback = int(params[1])
            min_dec  = float(params[2])
            abs_max  = float(params[3])
            col_name = f"ADX_Drop_{period}_{lookback}_{min_dec}_{abs_max}"

            if col_name not in df.columns:
                adx_col = f"ADX_{period}"
                if adx_col not in df.columns:
                    df, _ = IndicatorFactory.add_indicators(df, "ADX", str(period))

                adx             = df[adx_col]
                adx_max_recent  = adx.rolling(window=lookback).max()
                drop            = (adx < abs_max) & ((adx_max_recent - adx) >= min_dec)
                df[col_name]    = np.where(drop, 1, 0)

        # ── ATR — Average True Range (Wilder's RMA) ──────────────────────────
        elif indicator_name == "ATR":
            period   = int(_parse_params(param_str, [14])[0])
            col_name = f"ATR_{period}"
            if col_name not in df.columns:
                prev_close = df["Close"].shift(1)
                tr = pd.concat([
                    (df["High"] - df["Low"]).abs(),
                    (df["High"] - prev_close).abs(),
                    (df["Low"]  - prev_close).abs(),
                ], axis=1).max(axis=1)
                df[col_name] = _rma(tr, period)

        # ── Aroon Up / Down / Diff ───────────────────────────────────────────
        elif indicator_name in ("Aroon_Up", "Aroon_Down", "Aroon_Diff"):
            period      = int(_parse_params(param_str, [25])[0])
            up_col      = f"Aroon_Up_{period}"
            down_col    = f"Aroon_Down_{period}"
            diff_col    = f"Aroon_Diff_{period}"

            if up_col not in df.columns:
                # rolling argmax / argmin give the position of the extreme
                # within the window; convert to "periods since" = period - pos
                roll = period + 1   # window includes current bar
                # argmax/argmin index 0=oldest, period=current bar
                # Aroon Up = 100% when high is on the current bar (argmax==period)
                df[up_col]   = df["High"].rolling(roll).apply(
                    lambda x: x.argmax() / period * 100, raw=True)
                df[down_col] = df["Low"].rolling(roll).apply(
                    lambda x: x.argmin() / period * 100, raw=True)
                df[diff_col] = df[up_col] - df[down_col]

            col_map  = {"Aroon_Up": up_col, "Aroon_Down": down_col,
                        "Aroon_Diff": diff_col}
            col_name = col_map[indicator_name]

        # ── DI_Diff_MA — moving average of DI+ minus DI- ─────────────────────
        elif indicator_name == "DI_Diff_MA":
            params     = _parse_params(param_str, [14, 10])
            adx_period = int(params[0])
            ma_period  = int(params[1])
            col_name   = f"DI_Diff_MA_{adx_period}_{ma_period}"

            if col_name not in df.columns:
                di_diff_col = f"DI_Diff_{adx_period}"
                if di_diff_col not in df.columns:
                    df, _ = IndicatorFactory.add_indicators(df, "DI_Diff",
                                                            str(adx_period))
                df[col_name] = df[di_diff_col].rolling(window=ma_period).mean()

        # ── SMA3_Align — 3-SMA alignment (+1 bull / -1 bear / 0 mixed) ─────────
        elif indicator_name == "SMA3_Align":
            params       = _parse_params(param_str, [20, 50, 200])
            fast, med, slow = int(params[0]), int(params[1]), int(params[2])
            col_name     = f"SMA3_Align_{fast}_{med}_{slow}"

            if col_name not in df.columns:
                sma_fast = df["Close"].rolling(window=fast).mean()
                sma_med  = df["Close"].rolling(window=med).mean()
                sma_slow = df["Close"].rolling(window=slow).mean()

                bull_align = (sma_fast > sma_med) & (sma_med > sma_slow)
                bear_align = (sma_fast < sma_med) & (sma_med < sma_slow)

                df[col_name] = np.where(bull_align, 1,
                               np.where(bear_align, -1, 0)).astype(float)

        # ── SMA2_Align — 2-SMA alignment (+1 bull / -1 bear / 0 flat) ──────────
        elif indicator_name == "SMA2_Align":
            params       = _parse_params(param_str, [20, 50])
            fast, slow   = int(params[0]), int(params[1])
            col_name     = f"SMA2_Align_{fast}_{slow}"

            if col_name not in df.columns:
                sma_fast = df["Close"].rolling(window=fast).mean()
                sma_slow = df["Close"].rolling(window=slow).mean()

                df[col_name] = np.where(sma_fast > sma_slow,  1,
                               np.where(sma_fast < sma_slow, -1, 0)).astype(float)

        # ── EMA2_Align — 2-EMA alignment (+1 bull / -1 bear / 0 flat) ──────────
        elif indicator_name == "EMA2_Align":
            params       = _parse_params(param_str, [20, 50])
            fast, slow   = int(params[0]), int(params[1])
            col_name     = f"EMA2_Align_{fast}_{slow}"

            if col_name not in df.columns:
                ema_fast = df["Close"].ewm(span=fast, adjust=False).mean()
                ema_slow = df["Close"].ewm(span=slow, adjust=False).mean()

                df[col_name] = np.where(ema_fast > ema_slow,  1,
                               np.where(ema_fast < ema_slow, -1, 0)).astype(float)

        # ── EMA_SMA_Align — EMA(param0) vs SMA(param1) alignment (+1/-1/0) ─────
        elif indicator_name == "EMA_SMA_Align":
            params       = _parse_params(param_str, [20, 50])
            ema_p, sma_p = int(params[0]), int(params[1])
            col_name     = f"EMA_SMA_Align_{ema_p}_{sma_p}"

            if col_name not in df.columns:
                ema_line = df["Close"].ewm(span=ema_p, adjust=False).mean()
                sma_line = df["Close"].rolling(window=sma_p).mean()

                df[col_name] = np.where(ema_line > sma_line,  1,
                               np.where(ema_line < sma_line, -1, 0)).astype(float)

        # ── RSR_Rolling — Rolling Relative Strength vs benchmark ETF ────────
        # RSR(t,n) = (Close_t / Close_{t-n}) / (BenchClose_t / BenchClose_{t-n})
        # > 1.0 → outperformed benchmark over the window; < 1.0 → underperformed.
        # Bench_Close must be injected upstream (see quant/relative_strength.py).
        elif indicator_name == "RSR_Rolling":
            params   = _parse_params(param_str, [20])
            n        = int(params[0])
            col_name = f"RSR_Rolling_{n}"

            if col_name not in df.columns:
                if "Bench_Close" not in df.columns:
                    logger.warning(
                        "RSR_Rolling: no Bench_Close column — benchmark "
                        "unavailable; column will be NaN.")
                    df[col_name] = np.nan
                else:
                    bench = df["Bench_Close"].replace(0, np.nan)
                    stock_ret = df["Close"] / df["Close"].shift(n)
                    bench_ret = bench / bench.shift(n)
                    df[col_name] = (stock_ret / bench_ret).astype(float)

        # ── RS_Ratio_MA — price ratio vs benchmark, signal driven by SMA ────────
        # ratio(t) = Close_t / BenchClose_t
        # ma(t)    = SMA(ratio, n)
        # output   = +1 if ratio > ma (bullish), -1 if ratio < ma (bearish), 0 equal
        # Bench_Close must be injected upstream (see quant/relative_strength.py).
        elif indicator_name == "RS_Ratio_MA":
            params   = _parse_params(param_str, [42])
            n        = int(params[0])
            col_name = f"RS_Ratio_MA_{n}"

            if col_name not in df.columns:
                if "Bench_Close" not in df.columns:
                    logger.warning(
                        "RS_Ratio_MA: no Bench_Close column — benchmark "
                        "unavailable; column will be NaN.")
                    df[col_name] = np.nan
                else:
                    bench = df["Bench_Close"].replace(0, np.nan)
                    ratio = df["Close"] / bench
                    ma    = ratio.rolling(window=n).mean()
                    df[col_name] = np.where(ratio > ma,  1,
                                   np.where(ratio < ma, -1, 0)).astype(float)

        # ── Trinity_RRS — ATR-normalised relative momentum vs benchmark ─────────
        # Formula: (myMom - benchMom) / avg(myATR, benchATR) * mult
        # where myMom = close - close[len]  (absolute price change, not %)
        # Output smoothed with 3-bar EMA, clamped to [-20, 20].
        # Bench_Close must be injected upstream (see quant/relative_strength.py).
        elif indicator_name == "Trinity_RRS":
            params_p  = _parse_params(param_str, [14, 1.0])
            length    = int(params_p[0])
            mult      = float(params_p[1])
            col_name  = f"Trinity_RRS_{length}_{mult}"

            if col_name not in df.columns:
                if "Bench_Close" not in df.columns:
                    logger.warning(
                        "Trinity_RRS: no Bench_Close column — benchmark "
                        "unavailable; column will be NaN.")
                    df[col_name] = np.nan
                else:
                    bench = df["Bench_Close"].replace(0, np.nan)
                    # True-range ATR for the asset (matches TradingView ta.atr:
                    # true range + RMA smoothing). The benchmark only has Close
                    # injected, so |ΔClose| stays as its ATR proxy.
                    if "High" in df.columns and "Low" in df.columns:
                        prev_c = df["Close"].shift(1)
                        tr = pd.concat([
                            df["High"] - df["Low"],
                            (df["High"] - prev_c).abs(),
                            (df["Low"]  - prev_c).abs(),
                        ], axis=1).max(axis=1)
                    else:
                        tr = df["Close"].diff().abs()
                    my_atr    = tr.ewm(alpha=1.0 / length, adjust=False).mean()
                    bench_atr = bench.diff().abs().ewm(alpha=1.0 / length, adjust=False).mean()
                    atr_avg   = ((my_atr + bench_atr) / 2 * mult).replace(0, np.nan).ffill()
                    # guard against zero ATR (flat markets)
                    atr_avg   = atr_avg.where(atr_avg > 0, other=np.nan)

                    my_mom    = df["Close"] - df["Close"].shift(length)
                    bench_mom = bench - bench.shift(length)

                    rrs    = (my_mom - bench_mom) / atr_avg
                    rrs_ma = rrs.ewm(span=3, adjust=False).mean().clip(-20, 20)
                    df[col_name] = rrs_ma.astype(float)

        # ── PSAR_Trend — Parabolic SAR direction (+1 bull / -1 bear) ─────────
        elif indicator_name == "PSAR_Trend":
            step, max_af = _parse_params(param_str, [0.02, 0.2])
            col_name     = f"PSAR_Trend_{step}_{max_af}"

            if col_name not in df.columns:
                n = len(df)
                if n < 3:
                    df[col_name] = 0
                    return df, col_name

                # Pre-extract numpy arrays — avoids slow iloc calls inside the loop
                highs  = df["High"].values
                lows   = df["Low"].values
                closes = df["Close"].values

                psar  = np.zeros(n)
                trend = np.zeros(n)

                # Initialise direction from first two candles
                bull = closes[1] > closes[0]
                af   = step
                hp   = max(highs[0], highs[1])   # highest high seen in bull
                lp   = min(lows[0],  lows[1])    # lowest  low  seen in bear

                psar[1]  = lp if bull else hp
                trend[0] = 1 if bull else -1
                trend[1] = 1 if bull else -1

                for i in range(2, n):
                    if bull:
                        # Advance SAR toward the high, capped by last two lows
                        new_sar = psar[i - 1] + af * (hp - psar[i - 1])
                        psar[i] = min(new_sar, lows[i - 1], lows[i - 2])

                        if lows[i] < psar[i]:
                            # Price broke below SAR → reverse to bear
                            bull    = False
                            psar[i] = hp
                            lp      = lows[i]
                            af      = step
                        else:
                            if highs[i] > hp:
                                hp = highs[i]
                                af = min(af + step, max_af)
                    else:
                        # Advance SAR toward the low, capped by last two highs
                        new_sar = psar[i - 1] + af * (lp - psar[i - 1])
                        psar[i] = max(new_sar, highs[i - 1], highs[i - 2])

                        if highs[i] > psar[i]:
                            # Price broke above SAR → reverse to bull
                            bull    = True
                            psar[i] = lp
                            hp      = highs[i]
                            af      = step
                        else:
                            if lows[i] < lp:
                                lp = lows[i]
                                af = min(af + step, max_af)

                    trend[i] = 1 if bull else -1

                df[col_name] = trend

        # ── PSAR — raw SAR price values (used by P&F overlay) ────────────────────────────
        elif indicator_name == "PSAR":
            step, max_af = _parse_params(param_str, [0.02, 0.2])
            col_name     = f"PSAR_{step}_{max_af}"

            if col_name not in df.columns:
                n = len(df)
                if n < 3:
                    df[col_name] = np.nan
                    return df, col_name

                highs  = df["High"].values
                lows   = df["Low"].values
                closes = df["Close"].values

                psar = np.full(n, np.nan)

                bull = closes[1] > closes[0]
                af   = step
                hp   = max(highs[0], highs[1])
                lp   = min(lows[0],  lows[1])

                psar[1] = lp if bull else hp

                for i in range(2, n):
                    if bull:
                        new_sar = psar[i - 1] + af * (hp - psar[i - 1])
                        psar[i] = min(new_sar, lows[i - 1], lows[i - 2])

                        if lows[i] < psar[i]:
                            bull    = False
                            psar[i] = hp
                            lp      = lows[i]
                            af      = step
                        else:
                            if highs[i] > hp:
                                hp = highs[i]
                                af = min(af + step, max_af)
                    else:
                        new_sar = psar[i - 1] + af * (lp - psar[i - 1])
                        psar[i] = max(new_sar, highs[i - 1], highs[i - 2])

                        if highs[i] > psar[i]:
                            bull    = True
                            psar[i] = lp
                            hp      = highs[i]
                            af      = step
                        else:
                            if lows[i] < lp:
                                lp = lows[i]
                                af = min(af + step, max_af)

                df[col_name] = psar

        # ── RSI_Bounce — RSI crosses extreme threshold (overbought/oversold) with STATE ────
        elif indicator_name == "RSI_Bounce":
            params   = _parse_params(param_str, [14, 70, 30])
            period   = int(params[0])
            ob_level = float(params[1])  # overbought (typically 70)
            os_level = float(params[2])  # oversold (typically 30)
            col_name = f"RSI_Bounce_{period}_{ob_level}_{os_level}"
            
            if col_name not in df.columns:
                rsi_col = f"RSI_{period}"
                if rsi_col not in df.columns:
                    # Compute RSI if not already present
                    df, rsi_col = IndicatorFactory.add_indicators(df, "RSI", str(period))
                
                rsi = df[rsi_col].values
                n = len(rsi)
                bounce = np.zeros(n)
                state = 0  # Tracks current state: -1 (bearish), 0 (neutral), +1 (bullish)
                
                if n >= 1:
                    for i in range(n):
                        curr_rsi = rsi[i]
                        
                        if i == 0:
                            # First candle: initialize state based on RSI position
                            if curr_rsi > os_level and curr_rsi < ob_level:
                                state = 0  # Neutral zone
                            elif curr_rsi <= os_level:
                                state = 0  # Below oversold, neutral until bounce
                            elif curr_rsi >= ob_level:
                                state = 0  # Above overbought, neutral until drop
                            bounce[i] = state
                        else:
                            prev_rsi = rsi[i - 1]
                            
                            # Check for BULLISH bounce: RSI crosses above oversold from below
                            if state != 1 and prev_rsi <= os_level and curr_rsi > os_level:
                                state = 1  # Enter BULLISH state
                                bounce[i] = 1
                            # Check for reset of BULLISH state: RSI goes back below oversold
                            elif state == 1 and curr_rsi <= os_level:
                                state = 0  # Exit BULLISH state
                                bounce[i] = 0
                            # Check for BEARISH bounce: RSI crosses below overbought from above
                            elif state != -1 and prev_rsi >= ob_level and curr_rsi < ob_level:
                                state = -1  # Enter BEARISH state
                                bounce[i] = -1
                            # Check for reset of BEARISH state: RSI goes back above overbought
                            elif state == -1 and curr_rsi >= ob_level:
                                state = 0  # Exit BEARISH state
                                bounce[i] = 0
                            # Maintain current state in other conditions
                            else:
                                bounce[i] = state
                
                df[col_name] = bounce

        # ── StochRSI — true Stochastic of RSI (-2 to +2) ────────────────────────
        elif indicator_name == "StochRSI":
            params     = _parse_params(param_str, [14, 3, 80, 20])
            k_period   = int(params[0])
            d_period   = int(params[1])
            upper_band = float(params[2])
            lower_band = float(params[3])
            col_name   = f"StochRSI_{k_period}_{d_period}_{upper_band}_{lower_band}"

            if col_name not in df.columns:
                rsi_col = f"RSI_{k_period}"
                k_col   = f"StochRSI_K_{k_period}"
                d_col   = f"StochRSI_D_{k_period}_{d_period}"

                # Step 1: ensure RSI is present
                if rsi_col not in df.columns:
                    df, _ = IndicatorFactory.add_indicators(df, "RSI", str(k_period))

                if k_col not in df.columns:
                    # Step 2: apply rolling min/max to RSI (true StochRSI)
                    rsi          = df[rsi_col]
                    lowest_rsi   = rsi.rolling(window=k_period).min()
                    highest_rsi  = rsi.rolling(window=k_period).max()
                    denom        = (highest_rsi - lowest_rsi).replace(0, 1e-5)
                    df[k_col]    = 100 * (rsi - lowest_rsi) / denom

                if d_col not in df.columns:
                    df[d_col] = df[k_col].rolling(window=d_period).mean()

                pct_k, pct_d, signal = _stochrsi_core(
                    df[k_col], df[d_col], upper_band, lower_band
                )
                df[col_name] = signal

        # ── RSI_SMA — Simple Moving Average applied to RSI ────────────────────
        elif indicator_name == "RSI_SMA":
            params       = _parse_params(param_str, [14, 21])
            rsi_period   = int(params[0])
            sma_period   = int(params[1])
            rsi_col      = f"RSI_{rsi_period}"
            col_name     = f"RSI_SMA_{rsi_period}_{sma_period}"

            if col_name not in df.columns:
                # Step 1: Compute RSI if not already present
                if rsi_col not in df.columns:
                    df, _ = IndicatorFactory.add_indicators(df, "RSI", str(rsi_period))

                # Step 2: Calculate SMA of the RSI series
                df[col_name] = df[rsi_col].rolling(window=sma_period).mean()

        # ── Williams %R — momentum oscillator (0 to -100) ─────────────────────
        # %R = (Highest High - Close) / (Highest High - Lowest Low) * -100
        # Near   0 → overbought (typically > -20)
        # Near -100 → oversold   (typically < -80)
        elif indicator_name == "WilliamsR":
            period   = int(_parse_params(param_str, [14])[0])
            col_name = f"WilliamsR_{period}"
            if col_name not in df.columns:
                highest_high = df["High"].rolling(window=period).max()
                lowest_low   = df["Low"].rolling(window=period).min()
                denom        = (highest_high - lowest_low).replace(0, 1e-5)
                df[col_name] = -100 * (highest_high - df["Close"]) / denom

        return df, col_name
