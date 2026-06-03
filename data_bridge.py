"""
data_bridge.py
==============
BybitBridge fetches OHLCV candle data from Bybit (primary) with automatic
fallback to yfinance for stocks and ETFs.

Key features:
  - Per-thread HTTP sessions (thread-safe concurrent fetching).
  - Automatic pagination for requests exceeding Bybit's 1000-candle limit.
  - Parallel batch fetching via ThreadPoolExecutor.
  - Timezone output: all timestamps are localised to Europe/Athens (tz-naive).
"""

import os
import logging
import threading
import pandas as pd
from datetime import datetime, timedelta
from dotenv import load_dotenv
from pybit.unified_trading import HTTP
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeoutError

# Load API Keys from .env
load_dotenv()

logger = logging.getLogger("QuantBot.DataBridge")


class BybitBridge:
    def __init__(self):
        """Initializes connection for Bybit and prepares for yfinance fallback."""
        self.api_key    = os.getenv("BYBIT_API_KEY")
        self.api_secret = os.getenv("BYBIT_API_SECRET")
        # Thread-local storage: each thread gets its own HTTP session so that
        # concurrent calls in get_prices_batch don't share mutable session state.
        self._local = threading.local()
        # Symbols confirmed invalid on Bybit (e.g. stocks/ETFs) are cached here
        # so subsequent requests skip the Bybit attempt entirely.
        self._bybit_blacklist: set = set()
        self._blacklist_lock = threading.Lock()

    def _get_session(self) -> HTTP:
        """Return a per-thread pybit HTTP session (created lazily)."""
        if not hasattr(self._local, "session"):
            self._local.session = HTTP(
                testnet=False,
                api_key=self.api_key,
                api_secret=self.api_secret,
            )
        return self._local.session

    def _map_interval_yf(self, interval):
        """Maps Bybit-style intervals to yfinance-style intervals."""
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

    def _paginate_bybit(self, symbol, interval, limit, start_date):
        """Fetch >1000 candles from Bybit by making sequential paginated calls.

        When start_date is None the pages walk backwards (newest-first) using
        Bybit's 'end' parameter so the most-recent candles are always included.
        """
        tf_minutes = self._tf_to_minutes(interval)
        all_dfs = []
        remaining = limit

        if start_date:
            # Forward pagination: walk forward from start_date
            current_start = start_date
            while remaining > 0:
                batch = min(remaining, 1000)
                df = self.get_prices(symbol, interval, batch, current_start,
                                     _allow_yf_fallback=False)
                if df.empty:
                    break
                all_dfs.append(df)
                fetched = len(df)
                remaining -= fetched
                if fetched < batch:
                    break
                next_dt = df["Time"].iloc[-1] + timedelta(minutes=tf_minutes)
                current_start = next_dt.strftime("%Y-%m-%d %H:%M")
        else:
            # No start_date: fetch newest 1000, then walk backwards for more
            df = self.get_prices(symbol, interval, 1000, None,
                                 _allow_yf_fallback=False)
            if df.empty:
                return pd.DataFrame()
            all_dfs.append(df)
            remaining -= len(df)
            while remaining > 0 and len(df) == 1000:
                batch = min(remaining, 1000)
                end_dt = df["Time"].iloc[0] - timedelta(minutes=tf_minutes)
                end_str = end_dt.strftime("%Y-%m-%d %H:%M")
                df = self.get_prices(symbol, interval, batch, end_date=end_str,
                                     _allow_yf_fallback=False)
                if df.empty:
                    break
                all_dfs.insert(0, df)
                remaining -= len(df)
                if len(df) < batch:
                    break

        if not all_dfs:
            return pd.DataFrame()
        result = pd.concat(all_dfs, ignore_index=True)
        return result.drop_duplicates("Time").sort_values("Time").reset_index(drop=True)

    def get_prices(self, symbol="BTCUSDT", interval="60", limit=200,
                   start_date=None, end_date=None, _allow_yf_fallback=True):
        """
        Fetches OHLCV data.
        Supports 'start_date' (YYYY-MM-DD or YYYY-MM-DD HH:MM) for historical time travel.
        Supports 'end_date' for backward pagination (fetches candles ending at that time).
        Tries Bybit first; if it fails, uses yfinance.
        Automatically paginates when limit > 1000 (Bybit API cap per call).

        _allow_yf_fallback : internal flag. _paginate_bybit sets it False so its
        recursive calls stay Bybit-only — otherwise a stock would yfinance-fallback
        on every page and the dedup would collapse the result back to ~1000 bars.
        """
        if limit > 1000:
            paged = self._paginate_bybit(symbol, interval, limit, start_date)
            if not paged.empty:
                return paged
            # Bybit pagination returned nothing → non-Bybit symbol (stock/ETF).
            # The symbol is now blacklisted, so the Bybit attempt below is skipped
            # and the yfinance branch's .tail(limit) returns the whole available
            # window (e.g. ~3.5k 1h bars for AMD) instead of a hard-capped 1000.

        start_ts = None
        end_ts   = None
        dt_obj   = None

        if start_date:
            try:
                if len(start_date) > 10:
                    if start_date.count(":") == 1:
                        dt_obj = datetime.strptime(start_date, "%Y-%m-%d %H:%M")
                    else:
                        dt_obj = datetime.strptime(start_date, "%Y-%m-%d %H:%M:%S")
                else:
                    dt_obj = datetime.strptime(start_date, "%Y-%m-%d")
                start_ts = int(dt_obj.timestamp() * 1000)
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
                end_ts = int(end_obj.timestamp() * 1000)
            except Exception as e:
                logger.warning("End date format error for %r: %s", end_date, e)

        # --- Attempt 1: Bybit (Crypto) ---
        sym_upper = symbol.upper()
        with self._blacklist_lock:
            _bybit_skip = sym_upper in self._bybit_blacklist
        if not _bybit_skip:
            try:
                params = {
                    "category": "linear",
                    "symbol": sym_upper,
                    "interval": interval,
                    "limit": limit
                }

                if start_ts:
                    params["start"] = start_ts
                if end_ts:
                    params["end"] = end_ts

                response = self._get_session().get_kline(**params)

                if response['retCode'] == 0 and len(response['result']['list']) > 0:
                    data = response['result']['list']
                    df = pd.DataFrame(data, columns=[
                        'Time', 'Open', 'High', 'Low', 'Close', 'Volume', 'Turnover'
                    ])

                    df['Time'] = pd.to_datetime(pd.to_numeric(df['Time']), unit='ms')
                    df['Time'] = df['Time'].dt.tz_localize('UTC').dt.tz_convert('Europe/Athens').dt.tz_localize(None)

                    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                        df[col] = df[col].astype(float)
                    df.dropna(subset=['Open', 'High', 'Low', 'Close'], inplace=True)

                    # With start_ts only: Bybit returns ascending → keep as-is.
                    # All other cases (no date, end_date only): Bybit returns newest-first → reverse.
                    if start_ts and not end_ts:
                        return df.sort_values('Time').reset_index(drop=True)
                    else:
                        return df.iloc[::-1].reset_index(drop=True)
                elif response.get('retCode') == 10001:
                    # Symbol not found on Bybit — blacklist it permanently for this session.
                    with self._blacklist_lock:
                        self._bybit_blacklist.add(sym_upper)
                    logger.info("Bybit: %s blacklisted (not a Bybit symbol) — will use fallback directly.", sym_upper)

            except Exception as e:
                err_str = str(e)
                if "10001" in err_str or "Symbol Is Invalid" in err_str:
                    with self._blacklist_lock:
                        self._bybit_blacklist.add(sym_upper)
                    logger.info("Bybit: %s blacklisted (not a Bybit symbol) — will use fallback directly.", sym_upper)
                else:
                    logger.warning("Bybit unavailable for %s [%s]: %s — falling back to yfinance.", symbol, interval, e)

        # --- Attempt 2: yfinance (Stocks, ETFs, Indices) ---
        if not _allow_yf_fallback:
            # Bybit-only call (from _paginate_bybit): do not fall back to yfinance.
            return pd.DataFrame()
        try:
            import yfinance as yf  # lazy: only the stock/ETF fallback needs it
            yf_interval = self._map_interval_yf(interval)
            # yfinance does not support "4h"; fetch 1h and resample instead.
            needs_4h_resample = (yf_interval == "4h")
            fetch_interval = "1h" if needs_4h_resample else yf_interval
            ticker = yf.Ticker(symbol)

            if start_date:
                # yfinance only accepts YYYY-MM-DD; strip the time component.
                yf_start_str = start_date[:10]
                df_yf = ticker.history(start=yf_start_str, interval=fetch_interval)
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
                    df_yf = ticker.history(start=yf_start, interval=fetch_interval)
                else:
                    df_yf = ticker.history(start=yf_start, interval=fetch_interval).tail(limit)

            if df_yf.empty:
                logger.warning("[yfinance] Empty result for %s interval=%s (Bybit interval=%s).", symbol, fetch_interval, interval)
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

            # Ensure timezone is correctly adjusted to Greece for yfinance too
            df_yf['Time'] = pd.to_datetime(df_yf['Time'])
            if df_yf['Time'].dt.tz is not None:
                df_yf['Time'] = df_yf['Time'].dt.tz_convert('Europe/Athens').dt.tz_localize(None)
            else:
                df_yf['Time'] = df_yf['Time'].dt.tz_localize('UTC').dt.tz_convert('Europe/Athens').dt.tz_localize(None)

            # yfinance fetches from midnight; trim to the exact requested start time.
            if start_date and dt_obj:
                df_yf = df_yf[df_yf['Time'] >= dt_obj]
                df_yf = df_yf.head(limit)

            # Ensure standard columns and proper chronological order
            required_cols = ['Time', 'Open', 'High', 'Low', 'Close', 'Volume']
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

        Example
        -------
            results = bridge.get_prices_batch([
                ("BTCUSDT", "60",  250),
                ("ETHUSDT", "60",  250),
                ("BTCUSDT", "15",  250, "2024-01-01"),
            ])
            btc_df = results[("BTCUSDT", "60")]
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

    def get_funding_history(self, symbol: str,
                            start_ms: int = None,
                            end_ms: int = None) -> pd.DataFrame:
        """
        Fetch historical funding rates for a Bybit linear perpetual.

        Returns a DataFrame with columns:
            Time          — UTC-naive timestamp of each 8-hour settlement
            funding_rate  — decimal rate (e.g. 0.0001 = 0.01%)
        Returns an empty DataFrame on any error.
        """
        all_rows = []
        cursor   = None
        try:
            while True:
                params: dict = {
                    "category": "linear",
                    "symbol":   symbol.upper(),
                    "limit":    200,
                }
                if start_ms is not None:
                    params["startTime"] = int(start_ms)
                if end_ms is not None:
                    params["endTime"] = int(end_ms)
                if cursor:
                    params["cursor"] = cursor

                resp = self._get_session().get_funding_rate_history(**params)
                if resp.get("retCode") != 0:
                    logger.warning("get_funding_history: retCode=%s msg=%s",
                                   resp.get("retCode"), resp.get("retMsg"))
                    break

                rows = resp["result"].get("list", [])
                if not rows:
                    break
                all_rows.extend(rows)

                cursor = resp["result"].get("nextPageCursor") or ""
                if not cursor:
                    break

            if not all_rows:
                return pd.DataFrame()

            df = pd.DataFrame(all_rows)[["fundingRateTimestamp", "fundingRate"]].copy()
            df.columns = ["Time", "funding_rate"]
            df["Time"] = (pd.to_datetime(pd.to_numeric(df["Time"]), unit="ms", utc=True)
                          .dt.tz_localize(None))
            df["funding_rate"] = pd.to_numeric(df["funding_rate"], errors="coerce").fillna(0.0)
            return df.sort_values("Time").reset_index(drop=True)

        except Exception as exc:
            logger.warning("get_funding_history(%s): %s", symbol, exc)
            return pd.DataFrame()

    def get_closed_pnl(self, symbol: str = None,
                       start_ms: int = None, end_ms: int = None,
                       limit: int = 200) -> pd.DataFrame:
        """
        Fetch closed-position P&L history from Bybit (linear perpetuals).

        Returns a DataFrame with columns:
            close_time      — UTC-naive timestamp when the position was closed
            open_time       — UTC-naive timestamp when the position was opened
            symbol          — e.g. 'BTCUSDT'
            direction       — 'LONG' or 'SHORT'
            leverage        — integer leverage used
            size_usdt       — notional value in USDT (qty × avgEntryPrice)
            entry_price     — average entry price
            exit_price      — average exit price
            gross_pnl       — price-move P&L before any costs (USDT)
            net_pnl         — closedPnl from Bybit: actual net after ALL costs (fees + funding, USDT)
            fees_est        — total costs = gross_pnl − net_pnl (includes taker fees AND funding)
            net_pnl_pct     — net_pnl as % of margin (net_pnl / (size_usdt / leverage) * 100)
        """
        all_rows = []
        cursor   = None

        try:
            while True:
                params: dict = {"category": "linear", "limit": min(limit, 200)}
                if symbol:
                    params["symbol"] = symbol.upper()
                if start_ms is not None:
                    params["startTime"] = int(start_ms)
                if end_ms is not None:
                    params["endTime"] = int(end_ms)
                if cursor:
                    params["cursor"] = cursor

                resp = self._get_session().get_closed_pnl(**params)
                if resp.get("retCode") != 0:
                    logger.warning("get_closed_pnl: retCode=%s msg=%s",
                                   resp.get("retCode"), resp.get("retMsg"))
                    break

                rows = resp["result"].get("list", [])
                if not rows:
                    break
                all_rows.extend(rows)

                if len(all_rows) >= limit:
                    break

                cursor = resp["result"].get("nextPageCursor") or ""
                if not cursor:
                    break

        except Exception as exc:
            logger.warning("get_closed_pnl: %s", exc)

        if not all_rows:
            return pd.DataFrame()

        df = pd.DataFrame(all_rows)

        def _ts(col):
            return (pd.to_datetime(pd.to_numeric(df[col], errors="coerce"), unit="ms", utc=True)
                    .dt.tz_localize(None))

        df["close_time"]  = _ts("updatedTime")
        df["open_time"]   = _ts("createdTime")
        # side = closing order direction (Buy closes SHORT, Sell closes LONG)
        df["direction"]   = df["side"].map({"Buy": "SHORT", "Sell": "LONG"})
        df["leverage"]    = pd.to_numeric(df["leverage"], errors="coerce").fillna(1).astype(int)
        df["entry_price"] = pd.to_numeric(df["avgEntryPrice"], errors="coerce").fillna(0.0)
        df["exit_price"]  = pd.to_numeric(df["avgExitPrice"],  errors="coerce").fillna(0.0)
        df["qty"]         = pd.to_numeric(df["qty"],           errors="coerce").fillna(0.0)
        df["net_pnl"]     = pd.to_numeric(df["closedPnl"],     errors="coerce").fillna(0.0)

        # Notional value (USDT) = contracts × entry price
        df["size_usdt"] = (df["qty"] * df["entry_price"]).round(2)

        # Gross P&L from price movement (before fees)
        longs  = df["direction"] == "LONG"
        shorts = df["direction"] == "SHORT"
        df["gross_pnl"] = 0.0
        df.loc[longs,  "gross_pnl"] = (df.loc[longs,  "exit_price"] - df.loc[longs,  "entry_price"]) * df.loc[longs,  "qty"]
        df.loc[shorts, "gross_pnl"] = (df.loc[shorts, "entry_price"] - df.loc[shorts, "exit_price"]) * df.loc[shorts, "qty"]
        df["gross_pnl"] = df["gross_pnl"].round(4)

        df["fees_est"] = (df["gross_pnl"] - df["net_pnl"]).round(4)

        # Net P&L as % of deposited margin
        margin = (df["size_usdt"] / df["leverage"]).replace(0, float("nan"))
        df["net_pnl_pct"] = (df["net_pnl"] / margin * 100).round(3)

        cols = ["close_time", "open_time", "symbol", "direction", "leverage",
                "size_usdt", "entry_price", "exit_price",
                "gross_pnl", "fees_est", "net_pnl", "net_pnl_pct"]
        return (df[cols]
                .sort_values("close_time", ascending=False)
                .reset_index(drop=True))

    def get_open_positions(self, symbol: str = None) -> pd.DataFrame:
        """
        Fetch all currently open positions from Bybit (linear perpetuals).

        Returns a DataFrame with columns:
            symbol          — e.g. 'BTCUSDT'
            direction       — 'LONG' or 'SHORT'
            leverage        — integer leverage
            size_usdt       — notional value at entry  (qty × avg_entry_price)
            margin          — deposited margin  = size_usdt / leverage
            entry_price     — average entry price
            mark_price      — current mark price
            unrealized_pnl  — unrealized P&L in USDT (Bybit: unrealisedPnl)
            pnl_pct         — unrealized P&L as % of margin
            tp_price        — take-profit price (0.0 if not set)
            sl_price        — stop-loss price   (0.0 if not set)
            liq_price       — liquidation price  (0.0 if not applicable)
        Returns an empty DataFrame when no open positions or on error.
        """
        try:
            if symbol:
                params = {"category": "linear", "symbol": symbol.upper()}
            else:
                params = {"category": "linear", "settleCoin": "USDT"}

            resp = self._get_session().get_positions(**params)
            if resp.get("retCode") != 0:
                logger.warning("get_open_positions: retCode=%s msg=%s",
                               resp.get("retCode"), resp.get("retMsg"))
                return pd.DataFrame()

            rows = resp["result"].get("list", [])
            # Keep only positions with a non-zero contract size
            rows = [r for r in rows if float(r.get("size", 0) or 0) != 0]
            if not rows:
                return pd.DataFrame()

            df = pd.DataFrame(rows)

            def _num(col, default=0.0):
                return pd.to_numeric(df[col], errors="coerce").fillna(default)

            df["direction"]      = df["side"].map({"Buy": "LONG", "Sell": "SHORT"}).fillna("?")
            df["leverage"]       = _num("leverage").astype(int)
            df["entry_price"]    = _num("avgPrice")
            df["mark_price"]     = _num("markPrice")
            df["qty"]            = _num("size")
            df["unrealized_pnl"] = _num("unrealisedPnl")
            df["tp_price"]       = _num("takeProfit")
            df["sl_price"]       = _num("stopLoss")
            df["liq_price"]      = _num("liqPrice")

            # Notional value at entry (USDT) = qty × avg entry price
            df["size_usdt"] = (df["qty"] * df["entry_price"]).round(2)
            # Deposited margin
            lev_safe        = df["leverage"].replace(0, 1)
            df["margin"]    = (df["size_usdt"] / lev_safe).round(2)
            # P&L as % of deposited margin
            margin_safe     = df["margin"].replace(0, float("nan"))
            df["pnl_pct"]   = (df["unrealized_pnl"] / margin_safe * 100).round(3)

            cols = ["symbol", "direction", "leverage", "size_usdt", "margin",
                    "entry_price", "mark_price", "unrealized_pnl", "pnl_pct",
                    "tp_price", "sl_price", "liq_price"]
            return df[cols].reset_index(drop=True)

        except Exception as exc:
            logger.warning("get_open_positions: %s", exc)
            return pd.DataFrame()

    def get_fee_rates(self, symbol: str = "BTCUSDT") -> dict:
        """
        Fetch the actual taker/maker fee rates for this account from Bybit.
        Returns {"taker": float, "maker": float} in percent (e.g. 0.055),
        or {"taker": 0.0, "maker": 0.0} on failure.
        """
        try:
            resp = self._get_session().get_fee_rates(
                category="linear", symbol=symbol.upper())
            if resp.get("retCode") != 0:
                logger.warning("get_fee_rates: retCode=%s", resp.get("retCode"))
                return {"taker": 0.0, "maker": 0.0}
            item = resp["result"].get("list", [{}])[0]
            taker = round(float(item.get("takerFeeRate", 0.0)) * 100, 4)
            maker = round(float(item.get("makerFeeRate", 0.0)) * 100, 4)
            return {"taker": taker, "maker": maker}
        except Exception as exc:
            logger.warning("get_fee_rates: %s", exc)
            return {"taker": 0.0, "maker": 0.0}

    def get_usdt_balance(self) -> float:
        """
        Fetch available USDT wallet balance from Bybit.
        Tries UNIFIED account type first, falls back to CONTRACT.
        Returns the walletBalance as a float, or 0.0 on failure.
        """
        for account_type in ("UNIFIED", "CONTRACT"):
            try:
                resp = self._get_session().get_wallet_balance(
                    accountType=account_type, coin="USDT")
                if resp.get("retCode") != 0:
                    continue
                accounts = resp["result"].get("list", [])
                if not accounts:
                    continue
                coins = accounts[0].get("coin", [])
                for c in coins:
                    if c.get("coin") == "USDT":
                        return float(c.get("walletBalance", 0.0))
            except Exception as exc:
                logger.warning("get_usdt_balance(%s): %s", account_type, exc)
        return 0.0