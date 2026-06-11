"""Tests for the RSR_Direction indicator and its benchmark plumbing.

RSR_Direction = sign(RS - SMA(RS, N)), where RS = Close / Bench_Close.
Bench_Close is injected upstream by relative_strength.attach_benchmark; when it
is absent (unmapped symbol / failed fetch) the indicator degrades to neutral 0.
"""

import numpy as np
import pandas as pd
import pytest

from indicators import IndicatorFactory
import relative_strength as rsr


def _make_df(n=250, slope=0.5, start="2023-01-01"):
    t = pd.date_range(start, periods=n, freq="D")
    c = 100 + np.arange(n) * slope
    return pd.DataFrame(
        {"Time": t, "Open": c, "High": c, "Low": c, "Close": c, "Volume": 1.0})


def _fake_fetch(symbol, interval, limit):
    # Benchmark rises slower than the asset → relative strength trends up.
    n = 300
    t = pd.date_range("2023-01-01", periods=n, freq="D")
    c = 100 + np.arange(n) * 0.2
    return pd.DataFrame(
        {"Time": t, "Open": c, "High": c, "Low": c, "Close": c, "Volume": 1.0})


def test_neutral_when_benchmark_absent():
    df = _make_df()
    out, col = IndicatorFactory.add_indicators(df.copy(), "RSR_Direction", "63")
    assert col == "RSR_Direction_63"
    assert (out[col] == 0).all()          # no Bench_Close → all neutral


def test_signal_when_outperforming(monkeypatch):
    monkeypatch.setattr(rsr, "resolve_benchmark", lambda s: "XLK")
    df = _make_df(slope=0.5)
    out = rsr.attach_benchmark(df.copy(), "AAPL", "D", _fake_fetch, cache={})
    assert "Bench_Close" in out.columns
    assert len(out) == len(df)            # alignment preserves asset rows

    scored, col = IndicatorFactory.add_indicators(out, "RSR_Direction", "63")
    v = scored[col]
    assert set(v.unique()) <= {-1.0, 0.0, 1.0}
    assert (v.iloc[:62] == 0).all()       # warm-up (SMA needs 63 bars) → neutral
    assert (v.iloc[63:] == 1).all()       # asset outperforms → sustained bull


def test_signal_when_underperforming(monkeypatch):
    monkeypatch.setattr(rsr, "resolve_benchmark", lambda s: "XLK")
    df = _make_df(slope=0.05)             # asset rises slower than benchmark
    out = rsr.attach_benchmark(df.copy(), "AAPL", "D", _fake_fetch, cache={})
    scored, col = IndicatorFactory.add_indicators(out, "RSR_Direction", "63")
    assert (scored[col].iloc[63:] == -1).all()


def test_default_param_is_63(monkeypatch):
    monkeypatch.setattr(rsr, "resolve_benchmark", lambda s: "XLK")
    out = rsr.attach_benchmark(_make_df().copy(), "AAPL", "D", _fake_fetch, cache={})
    _, col = IndicatorFactory.add_indicators(out, "RSR_Direction", "")
    assert col == "RSR_Direction_63"


def test_benchmark_cache_reused(monkeypatch):
    monkeypatch.setattr(rsr, "resolve_benchmark", lambda s: "XLK")
    calls = {"n": 0}

    def counting_fetch(symbol, interval, limit):
        calls["n"] += 1
        return _fake_fetch(symbol, interval, limit)

    cache: dict = {}
    rsr.attach_benchmark(_make_df().copy(), "AAPL", "D", counting_fetch, cache)
    rsr.attach_benchmark(_make_df().copy(), "MSFT", "D", counting_fetch, cache)
    assert calls["n"] == 1                # both map to XLK → single fetch


def test_unmapped_symbol_skips(monkeypatch):
    monkeypatch.setattr(rsr, "resolve_benchmark", lambda s: None)
    df = _make_df()
    out = rsr.attach_benchmark(df.copy(), "ZZZZ", "D", _fake_fetch, cache={})
    assert "Bench_Close" not in out.columns
