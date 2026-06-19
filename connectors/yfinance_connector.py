from __future__ import annotations

import json
import logging
from pathlib import Path

import yfinance as yf

from analytics.portfolio_schema import OptionPosition, Portfolio, StockPosition
from connectors.base_connector import BaseConnector

logger = logging.getLogger("QuantBot.YFinanceConnector")

_PORTFOLIO_PATH = Path(__file__).parent.parent / "portfolios" / "paper_portfolio.json"


class YFinanceConnector(BaseConnector):

    @property
    def source_name(self) -> str:
        return "yfinance (paper)"

    def get_portfolio(self) -> tuple[Portfolio, dict]:
        try:
            raw = json.loads(_PORTFOLIO_PATH.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ConnectionError(f"Cannot read portfolio file: {exc}") from exc

        portfolio = Portfolio(**raw)
        market_data: dict = {}

        for pos in portfolio.positions:
            key = f"{pos.ticker}::{pos.position_type}"

            if isinstance(pos, StockPosition):
                try:
                    ticker = yf.Ticker(pos.ticker)
                    info = ticker.fast_info
                    price = getattr(info, "last_price", None)
                    if price is None:
                        logger.warning("No price for %s — skipping.", pos.ticker)
                        continue
                    market_data[key] = {
                        "current_price": float(price),
                        "market_value": float(price) * pos.shares,
                    }
                except Exception as exc:
                    logger.warning("yfinance error for %s: %s", pos.ticker, exc)

            elif isinstance(pos, OptionPosition):
                try:
                    ticker = yf.Ticker(pos.ticker)
                    expiry_str = pos.expiry.strftime("%Y-%m-%d")
                    available = ticker.options
                    if expiry_str not in available:
                        logger.warning(
                            "Option chain for %s expiry %s not available — marking IV as None.",
                            pos.ticker, expiry_str,
                        )
                        market_data[key] = {"last_price": None, "implied_volatility": None}
                        continue

                    chain = ticker.option_chain(expiry_str)
                    df = chain.calls if pos.option_type == "call" else chain.puts
                    row = df[df["strike"] == pos.strike]
                    if row.empty:
                        logger.warning(
                            "Strike %.2f not found in %s chain for %s %s.",
                            pos.strike, pos.option_type, pos.ticker, expiry_str,
                        )
                        market_data[key] = {"last_price": None, "implied_volatility": None}
                        continue

                    last_price = float(row["lastPrice"].iloc[0])
                    iv = row["impliedVolatility"].iloc[0]
                    implied_vol = float(iv) if iv is not None else None
                    market_data[key] = {
                        "last_price": last_price,
                        "implied_volatility": implied_vol,
                    }
                except Exception as exc:
                    logger.warning("yfinance option error for %s: %s", pos.ticker, exc)
                    market_data[key] = {"last_price": None, "implied_volatility": None}

        return portfolio, market_data

    def save_position(self, position_data: dict) -> None:
        raw = json.loads(_PORTFOLIO_PATH.read_text(encoding="utf-8"))
        raw["positions"].append(position_data)
        _PORTFOLIO_PATH.write_text(
            json.dumps(raw, indent=2, default=str), encoding="utf-8"
        )
