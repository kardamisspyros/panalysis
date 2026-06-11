"""
data_bridge.py
==============
MarketDataBridge fetches OHLCV candle data from yfinance
(stocks, ETFs, indices, commodities/futures).

Key features:
  - Parallel batch fetching via ThreadPoolExecutor.
  - 4h resampling (yfinance has no native 4h interval).
  - Timezone output: all timestamps are localised to Europe/Athens (tz-naive).

Interval convention is the app-wide legacy style:
  "1","5","15","30","60","240","D","W","M"  (mapped to yfinance intervals).
"""

import logging
import pandas as pd
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeoutError

logger = logging.getLogger("QuantBot.DataBridge")


class MarketDataBridge:
    def __init__(self):
        """yfinance-only market data bridge (no API keys required)."""
        pass

    def _map_interval_yf(self, interval):
        """Maps app-style intervals to yfinance-style intervals."""
        mapping = {
            "1":   "1m",
            "5":   "5m",
            "15":  "15m",
            "30":  "30m",
            "60":  "1h",
            "240": "4h",
            "D":   "1d",
            "W":   "1wk",
            "M":   "1mo",
        }
        return mapping.get(interval, "1h")

    def _tf_to_minutes(self, interval):
        return {"1": 1, "5": 5, "15": 15, "30": 30, "60": 60, "240": 240, "D": 1440, "W": 10080, "M": 43200}.get(interval, 60)

    def get_prices(self, symbol="SPY", interval="60", limit=200,
                   start_date=None, end_date=None):
        """
        Fetches OHLCV data from yfinance.

        Supports 'start_date' (YYYY-MM-DD or YYYY-MM-DD HH:MM) for historical
        time travel and 'end_date' to bound the window on the right.
        Returns a DataFrame with columns Time/Open/High/Low/Close/Volume
        (Time = Europe/Athens, tz-naive, ascending) or an empty DataFrame.
        """
        dt_obj  = None
        end_obj = None

        if start_date:
            try:
                if len(start_date) > 10:
                    if start_date.count(":") == 1:
                        dt_obj = datetime.strptime(start_date, "%Y-%m-%d %H:%M")
                    else:
                        dt_obj = datetime.strptime(start_date, "%Y-%m-%d %H:%M:%S")
                else:
                    dt_obj = datetime.strptime(start_date, "%Y-%m-%d")
            except Exception as e:
                logger.warning("Date format error for %r: %s — using latest data.", start_date, e)

        if end_date:
            try:
                if len(end_date) > 10:
                    if end_date.count(":") == 1:
                        end_obj = datetime.strptime(end_date, "%Y-%m-%d %H:%M")
                    else:
                        end_obj = datetime.strptime(end_date, "%Y-%m-%d %H:%M:%S")
                else:
                    end_obj = datetime.strptime(end_date, "%Y-%m-%d")
            except Exception as e:
                logger.warning("End date format error for %r: %s", end_date, e)

        try:
            import yfinance as yf  # lazy import keeps app startup fast
            yf_interval = self._map_interval_yf(interval)
            # yfinance does not support "4h"; fetch 1h and resample instead.
            needs_4h_resample = (yf_interval == "4h")
            fetch_interval = "1h" if needs_4h_resample else yf_interval
            ticker = yf.Ticker(symbol)

            _yf_kwargs = {}
            if end_obj is not None:
                # yfinance end is exclusive on the day boundary; pad one day.
                _yf_kwargs["end"] = (end_obj + timedelta(days=1)).strftime("%Y-%m-%d")

            if start_date:
                # yfinance only accepts YYYY-MM-DD; strip the time component.
                yf_start_str = start_date[:10]
                df_yf = ticker.history(start=yf_start_str, interval=fetch_interval, **_yf_kwargs)
            else:
                # Use explicit start date (more reliable than period= for futures/ETFs)
                _days_back = {
                    "1m": 7, "5m": 59, "15m": 59,
                    "1h": 729, "4h": 729, "1d": 1825,
                    "1wk": 1825, "1mo": 3650,
                }
                lookback_days = _days_back.get(yf_interval, 730)
                yf_start = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
                if needs_4h_resample:
                    # Don't tail yet — resample first, then trim to limit
                    df_yf = ticker.history(start=yf_start, interval=fetch_interval, **_yf_kwargs)
                else:
                    df_yf = ticker.history(start=yf_start, interval=fetch_interval, **_yf_kwargs).tail(limit)

            if df_yf.empty:
                logger.warning("[yfinance] Empty result for %s interval=%s.", symbol, fetch_interval)
                return pd.DataFrame()

            # Resample 1h → 4h; yfinance has no native "4h" interval.
            # origin="start" anchors at the first bar (market open) so 4h buckets
            # align with TradingView (e.g. 9:30-13:30 ET for NYSE).
            if needs_4h_resample:
                df_yf = df_yf.sort_index().resample("4h", origin="start").agg({
                    "Open":   "first",
                    "High":   "max",
                    "Low":    "min",
                    "Close":  "last",
                    "Volume": "sum",
                }).dropna(subset=["Close"])
                if not start_date:
                    df_yf = df_yf.tail(limit)

            # Format to match app's expectations
            df_yf = df_yf.reset_index()
            df_yf = df_yf.rename(columns={
                'Date': 'Time',
                'Datetime': 'Time',
                'Open': 'Open',
                'High': 'High',
                'Low': 'Low',
                'Close': 'Close',
                'Volume': 'Volume'
            })

            # Ensure timezone is correctly adjusted to Greece
            df_yf['Time'] = pd.to_datetime(df_yf['Time'])
            if df_yf['Time'].dt.tz is not None:
                df_yf['Time'] = df_yf['Time'].dt.tz_convert('Europe/Athens').dt.tz_localize(None)
            else:
                df_yf['Time'] = df_yf['Time'].dt.tz_localize('UTC').dt.tz_convert('Europe/Athens').dt.tz_localize(None)

            # yfinance fetches from midnight; trim to the exact requested start time.
            if start_date and dt_obj:
                df_yf = df_yf[df_yf['Time'] >= dt_obj]
                df_yf = df_yf.head(limit)
            if end_obj is not None:
                df_yf = df_yf[df_yf['Time'] <= end_obj]

            # Ensure standard columns and proper chronological order
            required_cols = ['Time', 'Open', 'High', 'Low', 'Close', 'Volume']
            df_yf = df_yf.dropna(subset=['Open', 'High', 'Low', 'Close'])
            return df_yf[required_cols].copy().sort_values('Time').reset_index(drop=True)

        except Exception as e:
            logger.error("Error fetching data for %s [%s]: %s", symbol, interval, e)
            return pd.DataFrame()

    def get_prices_batch(self, requests_list):
        """
        Fetch data for multiple (symbol, interval) pairs in parallel using ThreadPoolExecutor.

        Parameters
        ----------
        requests_list : list of tuples — either:
            (symbol, interval, limit)              — no start_date
            (symbol, interval, limit, start_date)  — with start_date

        Returns
        -------
        dict { (symbol, interval): DataFrame }
        """
        # Deduplicate: keep only the first entry for each (symbol, interval) pair.
        unique_requests = {}
        for req in requests_list:
            if len(req) == 3:
                sym, iv, lim = req
                sd = None
            else:
                sym, iv, lim, sd = req
            key = (sym, iv)
            if key not in unique_requests:
                unique_requests[key] = (sym, iv, lim, sd)

        if not unique_requests:
            return {}

        results = {}
        max_workers = min(len(unique_requests), 8)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_key = {
                executor.submit(
                    self.get_prices,
                    sym, iv, lim, sd
                ): key
                for key, (sym, iv, lim, sd) in unique_requests.items()
            }

            # as_completed raises TimeoutError during iteration (not at call site)
            # if any future hasn't finished within 30 s of the first call.
            try:
                for future in as_completed(future_to_key, timeout=30):
                    key = future_to_key[future]
                    try:
                        results[key] = future.result()
                    except Exception as e:
                        logger.error("Parallel fetch error for %s: %s", key, e)
                        results[key] = pd.DataFrame()
            except FuturesTimeoutError:
                logger.error(
                    "Batch fetch timed out after 30 s — %d/%d keys returned.",
                    len(results), len(unique_requests),
                )

            # Guarantee every requested key has an entry even if it timed out.
            for key in unique_requests:
                results.setdefault(key, pd.DataFrame())

        return results
