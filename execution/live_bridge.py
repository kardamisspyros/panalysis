"""
live_bridge.py
==============
One-call setup: creates every execution component and returns a ready
ExecutionEngine.  Import this in engine.py; touch nothing else.

Broker status (equity migration, 2026-06-11)
--------------------------------------------
No live broker is configured — the Freedom24 plan was cancelled and the
Bybit client was removed.  ``build_execution_engine`` (the live-money
path) therefore raises until a broker client is injected.  Paper trading
via ``build_paper_engine`` is fully functional (yfinance pricing).

Usage (paper)
-------------
    from live_bridge import build_paper_engine
    from paper_client import PaperBrokerClient
    from state_store import StateStore

    engine = build_paper_engine(PaperBrokerClient(), StateStore("paper_trading_state.db"))

    result = engine.on_signal(
        symbol      = "AAPL",
        signal      = "BUY",      # or "SELL" / "NONE"
        entry_price = 230.0,
        tp_price    = 240.0,      # optional
        sl_price    = 224.0,      # optional
        source      = "strategy_D",
    )
    # result.action → "opened" | "reversed" | "nothing" | "pending" | "rejected" | "error"
"""

from __future__ import annotations

import logging
from typing import Optional

from execution_engine import ExecutionEngine
from order_manager import OrderManager
from risk_manager import RiskConfig, RiskManager, DynamicRiskController
from signal_consumer import SignalConsumer
from state_store import StateStore

logger = logging.getLogger(__name__)


def build_execution_engine(
    broker_client=None,
    risk_config: Optional[RiskConfig] = None,
    db_path:     str               = "trading_state.db",
    drc:         Optional[DynamicRiskController] = None,
) -> ExecutionEngine:
    """
    Build and wire every layer of the execution stack around a LIVE broker
    client.

    Parameters
    ----------
    broker_client
        A connected broker client implementing the async client interface
        (place_order / cancel_order / get_order_status / get_positions /
        get_wallet_balance_usdt / get_closed_pnl / ping ...). No broker is
        currently configured — passing None raises immediately so a live
        order can never be attempted without an explicit, reviewed client.
    risk_config
        Custom RiskConfig.  Defaults to RiskConfig() (conservative values).
    db_path
        Path for the SQLite state file.

    Returns
    -------
    ExecutionEngine — fully wired, ready to accept on_signal() calls.
    """
    if broker_client is None:
        raise RuntimeError(
            "No live broker is configured (Bybit removed; no replacement "
            "selected). Use build_paper_engine() for paper trading, or inject "
            "a broker client implementing the async client interface.")

    store    = StateStore(db_path)
    orders   = OrderManager(broker_client, store)
    risk     = RiskManager(risk_config or RiskConfig(), store, broker_client)
    consumer = SignalConsumer(risk, orders, store)
    engine   = ExecutionEngine(consumer, orders, client=broker_client)

    engine._drc = drc if drc is not None else DynamicRiskController()

    logger.info(
        "ExecutionEngine ready  db=%s  sizing=%s",
        db_path, (risk_config or RiskConfig()).sizing_mode)

    return engine


def build_paper_engine(
    paper_client,
    store:       StateStore,
    risk_config: Optional[RiskConfig] = None,
    drc:         Optional[DynamicRiskController] = None,
) -> ExecutionEngine:
    """
    Build a paper-trading ExecutionEngine that uses a pre-created
    PaperBrokerClient and StateStore (both shared with the UI layer).

    Parameters
    ----------
    paper_client
        PaperBrokerClient instance already connected to the UI refresh loop.
    store
        StateStore instance already used by the UI to display orders.
    risk_config
        Custom RiskConfig.  Defaults to conservative values.

    Returns
    -------
    ExecutionEngine — fully wired, ready to accept on_signal() calls.
    """
    orders   = OrderManager(paper_client, store)
    risk     = RiskManager(risk_config or RiskConfig(), store, paper_client)
    consumer = SignalConsumer(risk, orders, store)
    engine   = ExecutionEngine(consumer, orders, client=paper_client)

    engine._drc = drc if drc is not None else DynamicRiskController()

    logger.info(
        "Paper ExecutionEngine ready  sizing=%s",
        (risk_config or RiskConfig()).sizing_mode)

    return engine
