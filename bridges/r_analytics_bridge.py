"""r_analytics_bridge.py — Layer-1 reader for the portfolio_analytics.R JSON bridge.

Ingests ``r_analytics_output.json`` (produced *offline* by ``portfolio_analytics.R``)
and exposes the backtest tear-sheet metrics + Monte Carlo summary as typed objects
for the UI / monitoring layer (Portfolio Risk Metrics section).

Architecture contract (CLAUDE.md / ARCHITECTURE.md):
  * Python NEVER computes these statistics — it only ingests R's output (Layer 2 → 1).
  * A missing or malformed bridge file is **silently skipped by design** → returns ``None``.
  * Key paths mirror ``portfolio_analytics.R::export_json()`` — the stable contract.
    Defensive aliases also accept the (older) key names documented in ARCHITECTURE.md
    so the reader keeps working if either side is updated first.

This module contains NO business logic and imports nothing from the UI layer.
The UI calls :func:`load_r_analytics` and renders :meth:`PortfolioRiskMetrics.display_rows`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_PATH = "r_analytics_output.json"


# ── helpers ───────────────────────────────────────────────────────────────────

def _first(d: dict[str, Any], *keys: str) -> Optional[float]:
    """Return the first present, numeric value among ``keys`` (defensive aliasing)."""
    for k in keys:
        if k in d and d[k] is not None:
            try:
                return float(d[k])
            except (TypeError, ValueError):
                continue
    return None


def _as_pct(value: Optional[float]) -> Optional[float]:
    """R emits returns / drawdowns as decimals (0.42 → 42%). Scale for display."""
    return None if value is None else value * 100.0


def _fmt_pct(value: Optional[float]) -> str:
    return "—" if value is None else f"{value:+.2f}%"


def _fmt_ratio(value: Optional[float]) -> str:
    return "—" if value is None else f"{value:.3f}"


# ── typed containers ──────────────────────────────────────────────────────────

@dataclass
class PerformanceMetrics:
    """Risk / return tear-sheet metrics (decimals stored raw; ``*_pct`` for display)."""

    sharpe_annualized: Optional[float] = None
    sortino_ratio:     Optional[float] = None
    calmar_ratio:      Optional[float] = None
    omega_ratio:       Optional[float] = None
    max_drawdown:      Optional[float] = None   # decimal (e.g. 0.111)
    var_95:            Optional[float] = None   # decimal
    cvar_95:           Optional[float] = None   # decimal (Expected Shortfall)
    ann_return:        Optional[float] = None   # decimal
    ann_std_dev:       Optional[float] = None   # decimal (annualised volatility)
    total_return:      Optional[float] = None   # decimal
    win_rate_pct:      Optional[float] = None   # already a percentage
    expected_value_per_trade: Optional[float] = None  # decimal
    n_obs:             Optional[int]   = None

    @classmethod
    def from_dict(cls, p: dict[str, Any]) -> "PerformanceMetrics":
        n_obs = _first(p, "n_obs", "n_trades")
        return cls(
            sharpe_annualized=_first(p, "sharpe_annualized", "sharpe_ratio"),
            sortino_ratio=_first(p, "sortino_ratio"),
            calmar_ratio=_first(p, "calmar_ratio"),
            omega_ratio=_first(p, "omega_ratio"),
            max_drawdown=_first(p, "max_drawdown", "max_drawdown_pct"),
            var_95=_first(p, "var_95"),
            cvar_95=_first(p, "cvar_95", "expected_shortfall_95"),
            ann_return=_first(p, "ann_return", "annualized_return", "annualized_return_pct"),
            ann_std_dev=_first(p, "ann_std_dev", "annualized_volatility"),
            total_return=_first(p, "total_return", "total_return_pct"),
            win_rate_pct=_first(p, "win_rate_pct"),
            expected_value_per_trade=_first(p, "expected_value_per_trade"),
            n_obs=None if n_obs is None else int(n_obs),
        )


@dataclass
class MonteCarloSummary:
    """Bootstrap simulation summary (drawdown / return / Expected-Shortfall tails)."""

    n_sims:      Optional[int]   = None
    conf_level:  Optional[float] = None
    dd_median:   Optional[float] = None   # decimal
    dd_p95:      Optional[float] = None   # decimal
    dd_worst:    Optional[float] = None   # decimal
    ret_mean:    Optional[float] = None   # decimal
    ret_p05:     Optional[float] = None   # decimal
    es_return:   Optional[float] = None   # decimal (Expected Shortfall on return)

    @classmethod
    def from_dict(cls, m: dict[str, Any]) -> "MonteCarloSummary":
        n_sims = _first(m, "n_sims", "n_simulations")
        return cls(
            n_sims=None if n_sims is None else int(n_sims),
            conf_level=_first(m, "conf_level", "confidence"),
            dd_median=_first(m, "dd_median", "median_max_dd_pct"),
            dd_p95=_first(m, "dd_p95"),
            dd_worst=_first(m, "dd_worst"),
            ret_mean=_first(m, "ret_mean"),
            ret_p05=_first(m, "ret_p05"),
            es_return=_first(m, "es_return", "expected_shortfall_95", "expected_shortfall_95_pct"),
        )


@dataclass
class PortfolioRiskMetrics:
    """Top-level container parsed from ``r_analytics_output.json``."""

    generated_at: Optional[str] = None
    symbol:       Optional[str] = None
    n_trades:     Optional[int] = None
    period_start: Optional[str] = None
    period_end:   Optional[str] = None
    performance:  PerformanceMetrics = field(default_factory=PerformanceMetrics)
    monte_carlo:  MonteCarloSummary  = field(default_factory=MonteCarloSummary)
    raw:          dict[str, Any]      = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PortfolioRiskMetrics":
        n_trades = d.get("n_trades")
        return cls(
            generated_at=d.get("generated_at"),
            symbol=d.get("symbol"),
            n_trades=None if n_trades is None else int(n_trades),
            period_start=d.get("period_start"),
            period_end=d.get("period_end"),
            performance=PerformanceMetrics.from_dict(d.get("performance", {}) or {}),
            monte_carlo=MonteCarloSummary.from_dict(d.get("monte_carlo", {}) or {}),
            raw=d,
        )

    def display_rows(self) -> list[tuple[str, str]]:
        """Pre-formatted ``(label, value)`` rows for the UI to render verbatim.

        Formatting lives here (Layer-1 plumbing) so widget callbacks stay logic-free.
        """
        p, mc = self.performance, self.monte_carlo
        return [
            ("Annualised Return",   _fmt_pct(_as_pct(p.ann_return))),
            ("Annualised Vol",      _fmt_pct(_as_pct(p.ann_std_dev))),
            ("Total Return",        _fmt_pct(_as_pct(p.total_return))),
            ("Sharpe (ann.)",       _fmt_ratio(p.sharpe_annualized)),
            ("Sortino",             _fmt_ratio(p.sortino_ratio)),
            ("Calmar",              _fmt_ratio(p.calmar_ratio)),
            ("Omega",               _fmt_ratio(p.omega_ratio)),
            ("Max Drawdown",        _fmt_pct(_as_pct(p.max_drawdown))),
            ("VaR 95%",             _fmt_pct(_as_pct(p.var_95))),
            ("CVaR 95% (ES)",       _fmt_pct(_as_pct(p.cvar_95))),
            ("Win Rate",            "—" if p.win_rate_pct is None else f"{p.win_rate_pct:.1f}%"),
            ("# Trades",            "—" if p.n_obs is None else f"{p.n_obs}"),
            ("MC Median Max DD",    _fmt_pct(_as_pct(mc.dd_median))),
            ("MC p95 Max DD",       _fmt_pct(_as_pct(mc.dd_p95))),
            ("MC Expected Shortfall", _fmt_pct(_as_pct(mc.es_return))),
        ]


# ── public entry point ────────────────────────────────────────────────────────

def load_r_analytics(path: str | Path = DEFAULT_PATH) -> Optional[PortfolioRiskMetrics]:
    """Load the R portfolio-analytics bridge file.

    Returns ``None`` if the file is absent or unreadable — a missing bridge file is
    expected and silently skipped (the R offline job may simply not have run yet).
    """
    p = Path(path)
    if not p.is_file():
        logger.debug("R analytics bridge not present (%s) — skipping.", p)
        return None

    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("R analytics bridge unreadable (%s): %s — skipping.", p, exc)
        return None

    if not isinstance(data, dict):
        logger.warning("R analytics bridge has unexpected top-level type %s — skipping.",
                       type(data).__name__)
        return None

    return PortfolioRiskMetrics.from_dict(data)


# ── self-test (no R required) ─────────────────────────────────────────────────

if __name__ == "__main__":
    import tempfile

    # Sample mirrors portfolio_analytics.R::export_json() actual output keys.
    sample = {
        "generated_at": "2026-06-04 12:00:00",
        "symbol": "BTCUSDT",
        "n_trades": 150,
        "period_start": "2025-01-01",
        "period_end": "2026-05-20",
        "performance": {
            "sharpe_annualized": 1.84, "sortino_ratio": 2.31, "calmar_ratio": 3.42,
            "omega_ratio": 1.55, "max_drawdown": 0.111, "var_95": -0.042,
            "cvar_95": -0.061, "ann_return": 0.381, "ann_std_dev": 0.207,
            "total_return": 0.423, "win_rate_pct": 58.7,
            "expected_value_per_trade": 0.0034, "n_obs": 150,
        },
        "monte_carlo": {
            "n_sims": 1000, "conf_level": 0.95, "dd_median": 0.094,
            "dd_p95": 0.182, "dd_worst": 0.265, "ret_mean": 0.40,
            "ret_p05": -0.05, "es_return": -0.182,
        },
    }

    with tempfile.TemporaryDirectory() as tmp:
        fp = Path(tmp) / "r_analytics_output.json"
        fp.write_text(json.dumps(sample), encoding="utf-8")

        m = load_r_analytics(fp)
        assert m is not None, "expected parse"
        assert m.symbol == "BTCUSDT"
        assert m.performance.sharpe_annualized == 1.84
        assert m.performance.n_obs == 150
        assert m.monte_carlo.es_return == -0.182

        rows = m.display_rows()
        assert ("Sharpe (ann.)", "1.840") in rows
        assert ("Max Drawdown", "+11.10%") in rows

        # Missing file → silently None
        assert load_r_analytics(Path(tmp) / "nope.json") is None

    # Defensive aliasing: documented (older ARCHITECTURE.md) key names still parse
    aliased = PortfolioRiskMetrics.from_dict({
        "symbol": "ETHUSDT",
        "performance": {"sharpe_ratio": 1.2, "max_drawdown_pct": 0.09},
        "monte_carlo": {"n_simulations": 5000, "expected_shortfall_95": -0.2},
    })
    assert aliased.performance.sharpe_annualized == 1.2
    assert aliased.monte_carlo.n_sims == 5000
    assert aliased.monte_carlo.es_return == -0.2

    print("r_analytics_bridge self-test: OK")
