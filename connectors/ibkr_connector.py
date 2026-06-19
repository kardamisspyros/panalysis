from __future__ import annotations

import logging
from datetime import date
from typing import Optional

from analytics.portfolio_schema import OptionPosition, Portfolio, StockPosition
from connectors.base_connector import BaseConnector

logger = logging.getLogger("QuantBot.IBKRConnector")

HOST = "127.0.0.1"
PORT = 4002
CLIENT_ID = 1

try:
    import ib_insync as _ibi
    _IB_AVAILABLE = True
except Exception as _ib_exc:
    _ibi = None  # type: ignore[assignment]
    _IB_AVAILABLE = False
    logger.warning("ib_insync unavailable: %s", _ib_exc)


class IBKRConnector(BaseConnector):

    @property
    def source_name(self) -> str:
        return "Interactive Brokers (live)"

    def get_portfolio(self) -> tuple[Portfolio, dict]:
        if not _IB_AVAILABLE:
            raise ConnectionError(
                f"ib_insync could not be imported. "
                f"Install it with: pip install ib_insync"
            )

        ib = _ibi.IB()
        try:
            try:
                ib.connect(HOST, PORT, clientId=CLIENT_ID, timeout=5)
            except ConnectionRefusedError as exc:
                raise ConnectionError(
                    f"IB Gateway not running on port {PORT}. "
                    f"Start IB Gateway first."
                ) from exc
            except _ibi.LoginFailed as exc:
                raise PermissionError(
                    f"IBKR authentication failed. Check credentials in IB Gateway."
                ) from exc

            items = ib.portfolio()
            positions: list = []
            today = date.today()

            for item in items:
                contract = item.contract
                sec_type = contract.secType

                if sec_type == "STK":
                    positions.append(StockPosition(
                        ticker=contract.symbol,
                        position_type="stock",
                        shares=float(item.position),
                        avg_cost=float(item.averageCost),
                        entry_date=today,
                        currency=contract.currency,
                    ))
                elif sec_type == "OPT":
                    expiry_raw = contract.lastTradeDateOrContractMonth
                    try:
                        exp_date = date(
                            int(expiry_raw[:4]),
                            int(expiry_raw[4:6]),
                            int(expiry_raw[6:8]),
                        )
                    except (ValueError, IndexError):
                        exp_date = today

                    opt_type: Optional[str] = None
                    if contract.right in ("C", "c"):
                        opt_type = "call"
                    elif contract.right in ("P", "p"):
                        opt_type = "put"
                    if opt_type is None:
                        logger.warning("Unknown option right '%s' — skipping.", contract.right)
                        continue

                    multiplier = int(contract.multiplier or 100)
                    contracts = max(1, abs(int(item.position)))

                    positions.append(OptionPosition(
                        ticker=contract.symbol,
                        position_type="option",
                        option_type=opt_type,
                        strike=float(contract.strike),
                        expiry=exp_date,
                        contracts=contracts,
                        avg_cost=float(item.averageCost) / multiplier,
                        entry_date=today,
                        currency=contract.currency,
                    ))
                else:
                    logger.info(
                        "Skipping unsupported IBKR secType '%s' for %s.",
                        sec_type, contract.symbol,
                    )

            logger.warning(
                "IBKR connector: entry_date set to today (%s) for all positions "
                "— IBKR does not provide original entry dates.",
                today,
            )

            portfolio = Portfolio(
                portfolio_id="ibkr_live",
                capital=sum(
                    p.shares * p.avg_cost if isinstance(p, StockPosition)
                    else p.contracts * 100 * p.avg_cost
                    for p in positions
                ) or 1.0,
                currency="USD",
                created_at=today,
                positions=positions,
            )

            market_data: dict = {}
            for item in items:
                contract = item.contract
                sec_type = contract.secType
                sym = contract.symbol

                if sec_type == "STK":
                    key = f"{sym}::stock"
                    market_data[key] = {
                        "current_price": float(item.marketPrice),
                        "market_value": float(item.marketValue),
                    }
                elif sec_type == "OPT":
                    key = f"{sym}::option"
                    market_data[key] = {
                        "last_price": float(item.marketPrice),
                        "implied_volatility": None,
                    }

            return portfolio, market_data

        finally:
            try:
                ib.disconnect()
            except Exception:
                pass
