"""
live_bridge.py
==============
One-call setup: creates every execution component and returns a ready
ExecutionEngine.  Import this in engine.py; touch nothing else.

Environment variables required (set in .env or OS):
    BYBIT_API_KEY       your Bybit API key
    BYBIT_API_SECRET    your Bybit API secret

Usage
-----
    from live_bridge import build_execution_engine
    from risk_manager import RiskConfig

    exec_engine = build_execution_engine(testnet=True)        # defaults
    exec_engine = build_execution_engine(                      # custom risk
        testnet     = False,
        risk_config = RiskConfig(
            sizing_mode        = "risk_pct",
            risk_per_trade_pct = 1.0,
            max_open_positions = 2,
            daily_loss_limit_pct = 3.0,
        ),
    )

    # Then on every signal:
    result = exec_engine.on_signal(
        symbol      = "BTCUSDT",
        signal      = "BUY",      # or "SELL" / "NONE"
        entry_price = 67_430.0,
        tp_price    = 68_800.0,   # optional
        sl_price    = 66_500.0,   # optional
        source      = "strategy_5m",
    )
    # result.action → "opened" | "reversed" | "nothing" | "pending" | "rejected" | "error"
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from async_loop import run_sync
from bybit_client import AsyncBybitClient, BybitConfig
from execution_engine import ExecutionEngine
from order_manager import OrderManager
from risk_manager import RiskConfig, RiskManager, DynamicRiskController
from signal_consumer import SignalConsumer
from state_store import StateStore

logger = logging.getLogger(__name__)


def build_execution_engine(
    testnet:     bool              = True,
    risk_config: Optional[RiskConfig] = None,
    db_path:     str               = "trading_state.db",
    drc:         Optional[DynamicRiskController] = None,
) -> ExecutionEngine:
    """
    Build and wire every layer of the execution stack.

    Parameters
    ----------
    testnet
        True  → Bybit testnet (safe for development / paper trading).
        False → Bybit mainnet (real money — double-check risk_config first).
    risk_config
        Custom RiskConfig.  Defaults to RiskConfig() which uses conservative
        testnet-appropriate values (risk_pct 1%, max 3 positions, 5% daily loss).
    db_path
        Path for the SQLite state file.  Relative paths resolve from the
        working directory (same folder as engine.py).

    Returns
    -------
    ExecutionEngine — fully wired, ready to accept on_signal() calls.
    """
    key    = os.environ.get("BYBIT_API_KEY",    "").strip()
    secret = os.environ.get("BYBIT_API_SECRET", "").strip()
    if not key or not secret:
        raise EnvironmentError(
            "BYBIT_API_KEY and BYBIT_API_SECRET must be set in the environment.")
    cfg    = BybitConfig(api_key=key, api_secret=secret, testnet=testnet)
    client = AsyncBybitClient(cfg)

    # Verify connectivity before handing the engine back to the caller.
    # ping() is async; dispatch it on the shared loop and block for the result.
    if not run_sync(client.ping()):
        raise RuntimeError(
            "Bybit connectivity check failed — verify API keys and network access.")

    store    = StateStore(db_path)
    orders   = OrderManager(client, store)
    risk     = RiskManager(risk_config or RiskConfig(), store, client)
    consumer = SignalConsumer(risk, orders, store)
    engine   = ExecutionEngine(consumer, orders, client=client)

    engine._drc = drc if drc is not None else DynamicRiskController()

    logger.info(
        "ExecutionEngine ready  testnet=%s  db=%s  sizing=%s",
        testnet, db_path, (risk_config or RiskConfig()).sizing_mode)

    return engine


def build_paper_engine(
    paper_client,
    store:       StateStore,
    risk_config: Optional[RiskConfig] = None,
    drc:         Optional[DynamicRiskController] = None,
) -> ExecutionEngine:
    """
    Build a paper-trading ExecutionEngine that uses a pre-created
    PaperBybitClient and StateStore (both shared with the UI layer).

    Parameters
    ----------
    paper_client
        PaperBybitClient instance already connected to the UI refresh loop.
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
