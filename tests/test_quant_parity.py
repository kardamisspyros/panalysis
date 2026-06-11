"""
test_quant_parity.py
====================
Phase 0.5 — Scalar vs Vectorized overlay parity tests.

Asserts that QuantOverlay.step() (scalar path) and overlay_vec() (vectorized
path) produce bit-for-bit identical results on the same input for every model
combination.  This is the guardrail that keeps "works everywhere" true over time.

Run with:
    pytest test_quant_parity.py -v
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from quant_overlay import QuantConfig, QuantOverlay, OverlayResult, overlay_vec


# ── Helpers ────────────────────────────────────────────────────────────────────

RNG = np.random.default_rng(2026)
N   = 150  # bars per test run


def _random_inputs(n: int = N) -> dict:
    """Generate a consistent set of random inputs for one parity run."""
    return {
        "s_arr":       RNG.uniform(-100.0, 100.0, n).astype(float),
        "T_base":      float(RNG.uniform(20.0, 80.0)),
        "sigma_t_arr": RNG.uniform(0.5, 5.0, n).astype(float),
        "sigma_bar":   float(RNG.uniform(1.0, 3.0)),
        "P_trend_arr": RNG.uniform(0.0, 1.0, n).astype(float),
        "p_meta_arr":  RNG.uniform(0.0, 1.0, n).astype(float),
    }


def _scalar_run(cfg: QuantConfig, inp: dict) -> dict[str, np.ndarray]:
    """Run the scalar overlay bar-by-bar and collect results into arrays."""
    n   = len(inp["s_arr"])
    ov  = QuantOverlay(cfg)
    out: dict[str, list] = {
        "s_hat": [], "T_t": [], "m_vol": [],
        "regime_factor": [], "gate_pass": [], "p_meta_factor": [],
    }
    for i in range(n):
        r: OverlayResult = ov.step(
            s         = float(inp["s_arr"][i]),
            T_base    = inp["T_base"],
            sigma_t   = float(inp["sigma_t_arr"][i]),
            sigma_bar = inp["sigma_bar"],
            P_trend   = float(inp["P_trend_arr"][i]),
            p_meta    = float(inp["p_meta_arr"][i]),
        )
        out["s_hat"].append(r.s_hat)
        out["T_t"].append(r.T_t)
        out["m_vol"].append(r.m_vol)
        out["regime_factor"].append(r.regime_factor)
        out["gate_pass"].append(r.gate_pass)
        out["p_meta_factor"].append(r.p_meta_factor)
    return {k: np.array(v) for k, v in out.items()}


def _vec_run(cfg: QuantConfig, inp: dict) -> dict[str, np.ndarray]:
    """Run the vectorized overlay."""
    return overlay_vec(
        s_arr        = inp["s_arr"],
        T_base       = inp["T_base"],
        config       = cfg,
        sigma_t_arr  = inp["sigma_t_arr"],
        sigma_bar    = inp["sigma_bar"],
        P_trend_arr  = inp["P_trend_arr"],
        p_meta_arr   = inp["p_meta_arr"],
    )


def _assert_parity(cfg: QuantConfig, label: str, inp: dict | None = None) -> None:
    """Assert scalar == vectorized for all output fields under given config."""
    if inp is None:
        inp = _random_inputs()
    sc  = _scalar_run(cfg, inp)
    vec = _vec_run(cfg, inp)
    for key in ("s_hat", "T_t", "m_vol", "regime_factor", "p_meta_factor"):
        assert np.allclose(sc[key], vec[key], rtol=0, atol=0), (
            f"[{label}] parity mismatch in '{key}': "
            f"max_diff={np.max(np.abs(sc[key] - vec[key]))}"
        )
    # gate_pass is bool — must be exactly equal
    assert np.array_equal(sc["gate_pass"], vec["gate_pass"]), (
        f"[{label}] gate_pass parity mismatch"
    )


# ── Tests ──────────────────────────────────────────────────────────────────────

class TestParityAllOff:
    """All flags OFF → identity pass-through, scalar == vectorized trivially."""

    def test_all_off_identity(self):
        inp = _random_inputs()
        cfg = QuantConfig()
        sc  = _scalar_run(cfg, inp)
        vec = _vec_run(cfg, inp)
        # Identity checks
        assert np.allclose(sc["s_hat"], inp["s_arr"]),   "scalar: s_hat != s when Kalman OFF"
        assert np.allclose(vec["s_hat"], inp["s_arr"]),  "vec: s_hat != s when Kalman OFF"
        assert np.allclose(sc["T_t"],   inp["T_base"]),  "scalar: T_t != T_base when GARCH OFF"
        assert np.allclose(vec["T_t"],  inp["T_base"]),  "vec: T_t != T_base when GARCH OFF"
        assert np.allclose(sc["m_vol"],  1.0),           "scalar: m_vol != 1.0 when sizing OFF"
        assert np.allclose(vec["m_vol"], 1.0),           "vec: m_vol != 1.0 when sizing OFF"
        assert np.allclose(sc["regime_factor"],  1.0),   "scalar: regime_factor != 1.0 when HMM OFF"
        assert np.allclose(vec["regime_factor"], 1.0),   "vec: regime_factor != 1.0 when HMM OFF"
        assert sc["gate_pass"].all(),                    "scalar: gate_pass not all True when HMM OFF"
        assert vec["gate_pass"].all(),                   "vec: gate_pass not all True when HMM OFF"
        assert np.allclose(sc["p_meta_factor"],  1.0),   "scalar: p_meta_factor != 1.0 when Meta OFF"
        assert np.allclose(vec["p_meta_factor"], 1.0),   "vec: p_meta_factor != 1.0 when Meta OFF"
        _assert_parity(cfg, "all_off", inp)

    def test_all_off_parity_across_multiple_seeds(self):
        rng = np.random.default_rng(9999)
        cfg = QuantConfig()
        for seed in range(10):
            inp = {
                "s_arr":       rng.uniform(-100, 100, N).astype(float),
                "T_base":      float(rng.uniform(10, 90)),
                "sigma_t_arr": rng.uniform(0.1, 10, N).astype(float),
                "sigma_bar":   float(rng.uniform(0.5, 5)),
                "P_trend_arr": rng.uniform(0, 1, N).astype(float),
                "p_meta_arr":  rng.uniform(0, 1, N).astype(float),
            }
            _assert_parity(cfg, f"all_off_seed{seed}", inp)


class TestParityKalmanOnly:
    """Kalman ON — scalar and vectorized must track identically bar-by-bar."""

    def test_kalman_default_params(self):
        _assert_parity(QuantConfig(use_kalman=True), "kalman_default")

    def test_kalman_fast_Q(self):
        _assert_parity(QuantConfig(use_kalman=True, kalman_Q=1e-1, kalman_R=1e-3), "kalman_fast_Q")

    def test_kalman_slow_Q(self):
        _assert_parity(QuantConfig(use_kalman=True, kalman_Q=1e-6, kalman_R=1e-1), "kalman_slow_Q")

    def test_kalman_smoothing_reduces_variance(self):
        inp = _random_inputs()
        cfg = QuantConfig(use_kalman=True, kalman_Q=1e-4, kalman_R=1e-1)
        sc  = _scalar_run(cfg, inp)
        raw_var  = float(np.var(inp["s_arr"]))
        hat_var  = float(np.var(sc["s_hat"]))
        assert hat_var < raw_var, (
            f"Kalman ON: smoothed variance {hat_var:.4f} should be < raw {raw_var:.4f}"
        )
        _assert_parity(cfg, "kalman_smoothing", inp)


class TestParityGarchOnly:
    """GARCH threshold or sizing ON — scalar and vectorized must match."""

    def test_garch_threshold_only(self):
        _assert_parity(QuantConfig(use_garch_threshold=True), "garch_threshold_only")

    def test_garch_sizing_only(self):
        _assert_parity(QuantConfig(use_garch_sizing=True), "garch_sizing_only")

    def test_garch_both(self):
        _assert_parity(QuantConfig(use_garch_threshold=True, use_garch_sizing=True), "garch_both")

    def test_garch_custom_params(self):
        cfg = QuantConfig(
            use_garch_threshold=True, use_garch_sizing=True,
            garch_gamma=2.0, garch_T_min_factor=0.3, garch_T_max_factor=3.0,
            garch_m_vol_min=0.2, garch_m_vol_max=1.5,
        )
        _assert_parity(cfg, "garch_custom_params")

    def test_garch_zero_sigma_bar_degenerates_gracefully(self):
        inp = _random_inputs()
        inp["sigma_bar"] = 0.0  # degenerate: no baseline vol estimate
        cfg = QuantConfig(use_garch_threshold=True, use_garch_sizing=True)
        sc  = _scalar_run(cfg, inp)
        vec = _vec_run(cfg, inp)
        # Should fall back to (T_base, 1.0) — no crash
        assert np.allclose(sc["T_t"],  inp["T_base"]), "degenerate sigma_bar: T_t should == T_base"
        assert np.allclose(vec["T_t"], inp["T_base"]), "degenerate sigma_bar: T_t should == T_base"
        assert np.allclose(sc["m_vol"],  1.0),         "degenerate sigma_bar: m_vol should == 1.0"
        assert np.allclose(vec["m_vol"], 1.0),         "degenerate sigma_bar: m_vol should == 1.0"
        _assert_parity(cfg, "garch_zero_sigma_bar", inp)


class TestParityHmmOnly:
    """HMM ON — gate and regime_factor must be identical."""

    def test_hmm_default_tau(self):
        _assert_parity(QuantConfig(use_hmm=True), "hmm_default_tau")

    def test_hmm_low_tau(self):
        _assert_parity(QuantConfig(use_hmm=True, hmm_tau=0.2), "hmm_low_tau")

    def test_hmm_high_tau(self):
        _assert_parity(QuantConfig(use_hmm=True, hmm_tau=0.9), "hmm_high_tau")

    def test_hmm_gate_blocks_below_tau(self):
        tau = 0.6
        cfg = QuantConfig(use_hmm=True, hmm_tau=tau)
        inp = _random_inputs()
        sc  = _scalar_run(cfg, inp)
        # Verify gate logic is correct (not just parity)
        for i, p_trend in enumerate(inp["P_trend_arr"]):
            expected = bool(p_trend >= tau)
            assert bool(sc["gate_pass"][i]) == expected, (
                f"HMM gate wrong at bar {i}: P_trend={p_trend:.3f} tau={tau}"
            )
        _assert_parity(cfg, "hmm_gate_correctness", inp)


class TestParityMetaOnly:
    """Meta-Labeling ON — sizing factor must be identical."""

    def test_meta_default_p0(self):
        _assert_parity(QuantConfig(use_meta=True), "meta_default_p0")

    def test_meta_low_p0(self):
        _assert_parity(QuantConfig(use_meta=True, meta_p0=0.3), "meta_low_p0")

    def test_meta_high_p0(self):
        _assert_parity(QuantConfig(use_meta=True, meta_p0=0.8), "meta_high_p0")

    def test_meta_factor_calibration(self):
        """f(p=1.0) = 1.0, f(p=p0) = 0.0, midpoint linear."""
        p0  = 0.6
        cfg = QuantConfig(use_meta=True, meta_p0=p0)
        inp = _random_inputs(1)
        for p_meta, expected in [(1.0, 1.0), (p0, 0.0), (0.0, 0.0)]:
            inp["p_meta_arr"][0] = p_meta
            sc  = _scalar_run(cfg, inp)
            assert math.isclose(sc["p_meta_factor"][0], expected, abs_tol=1e-9), (
                f"Meta factor wrong: p={p_meta} p0={p0} → {sc['p_meta_factor'][0]} != {expected}"
            )
        _assert_parity(cfg, "meta_calibration", inp)


class TestParityAllOn:
    """All models ON simultaneously — the hardest parity scenario."""

    def test_all_on_default_params(self):
        cfg = QuantConfig(
            use_kalman=True, use_garch_threshold=True, use_garch_sizing=True,
            use_hmm=True, use_meta=True,
        )
        _assert_parity(cfg, "all_on_default")

    def test_all_on_custom_params(self):
        cfg = QuantConfig(
            use_kalman=True, kalman_Q=5e-4, kalman_R=5e-3,
            use_garch_threshold=True, garch_gamma=1.5, garch_T_min_factor=0.4,
            use_garch_sizing=True, garch_m_vol_max=1.8,
            use_hmm=True, hmm_tau=0.55,
            use_meta=True, meta_p0=0.45,
        )
        _assert_parity(cfg, "all_on_custom")

    def test_all_on_multiple_seeds(self):
        rng = np.random.default_rng(31415)
        cfg = QuantConfig(
            use_kalman=True, use_garch_threshold=True, use_garch_sizing=True,
            use_hmm=True, use_meta=True,
        )
        for seed in range(5):
            inp = {
                "s_arr":       rng.uniform(-100, 100, N).astype(float),
                "T_base":      float(rng.uniform(15, 85)),
                "sigma_t_arr": rng.uniform(0.3, 8, N).astype(float),
                "sigma_bar":   float(rng.uniform(1, 4)),
                "P_trend_arr": rng.uniform(0, 1, N).astype(float),
                "p_meta_arr":  rng.uniform(0, 1, N).astype(float),
            }
            _assert_parity(cfg, f"all_on_seed{seed}", inp)


class TestParityEdgeCases:
    """Boundary inputs and degenerate cases."""

    def test_single_bar(self):
        cfg = QuantConfig(use_kalman=True, use_hmm=True, use_meta=True)
        _assert_parity(cfg, "single_bar", _random_inputs(1))

    def test_two_bars(self):
        cfg = QuantConfig(use_kalman=True, use_garch_threshold=True, use_garch_sizing=True)
        _assert_parity(cfg, "two_bars", _random_inputs(2))

    def test_constant_score(self):
        inp = _random_inputs()
        inp["s_arr"][:] = 50.0  # constant score
        cfg = QuantConfig(use_kalman=True)
        sc  = _scalar_run(cfg, inp)
        # Kalman on a constant signal should converge toward the constant
        assert all(math.isfinite(v) for v in sc["s_hat"]), "Kalman: non-finite s_hat on constant input"
        _assert_parity(cfg, "constant_score", inp)

    def test_zero_scores(self):
        inp = _random_inputs()
        inp["s_arr"][:] = 0.0
        _assert_parity(QuantConfig(use_kalman=True), "zero_scores", inp)

    def test_extreme_scores(self):
        inp = _random_inputs()
        inp["s_arr"][::2]  =  1e6
        inp["s_arr"][1::2] = -1e6
        _assert_parity(QuantConfig(use_kalman=True), "extreme_scores", inp)

    def test_p_trend_all_ones_hmm_passes(self):
        inp = _random_inputs()
        inp["P_trend_arr"][:] = 1.0
        cfg = QuantConfig(use_hmm=True, hmm_tau=0.99)
        sc  = _scalar_run(cfg, inp)
        assert sc["gate_pass"].all(), "gate should pass for P_trend=1.0 > tau=0.99"
        _assert_parity(cfg, "p_trend_all_ones", inp)

    def test_p_trend_all_zeros_hmm_blocks(self):
        inp = _random_inputs()
        inp["P_trend_arr"][:] = 0.0
        cfg = QuantConfig(use_hmm=True, hmm_tau=0.01)
        sc  = _scalar_run(cfg, inp)
        assert not sc["gate_pass"].any(), "gate should block for P_trend=0.0 < tau=0.01"
        _assert_parity(cfg, "p_trend_all_zeros", inp)


class TestQuantConfigRoundTrip:
    """Phase 0.4 — QuantConfig round-trips through dict serialization."""

    def _to_dict(self, cfg: QuantConfig) -> dict:
        return {
            "use_kalman":           cfg.use_kalman,
            "kalman_Q":             cfg.kalman_Q,
            "kalman_R":             cfg.kalman_R,
            "use_garch_threshold":  cfg.use_garch_threshold,
            "garch_gamma":          cfg.garch_gamma,
            "garch_T_min_factor":   cfg.garch_T_min_factor,
            "garch_T_max_factor":   cfg.garch_T_max_factor,
            "use_garch_sizing":     cfg.use_garch_sizing,
            "garch_m_vol_min":      cfg.garch_m_vol_min,
            "garch_m_vol_max":      cfg.garch_m_vol_max,
            "use_hmm":              cfg.use_hmm,
            "hmm_tau":              cfg.hmm_tau,
            "use_meta":             cfg.use_meta,
            "meta_p0":              cfg.meta_p0,
        }

    def _from_dict(self, d: dict) -> QuantConfig:
        return QuantConfig(
            use_kalman          = bool(d.get("use_kalman",          False)),
            kalman_Q            = float(d.get("kalman_Q",           1e-4)),
            kalman_R            = float(d.get("kalman_R",           1e-2)),
            use_garch_threshold = bool(d.get("use_garch_threshold", False)),
            garch_gamma         = float(d.get("garch_gamma",        1.0)),
            garch_T_min_factor  = float(d.get("garch_T_min_factor", 0.5)),
            garch_T_max_factor  = float(d.get("garch_T_max_factor", 2.0)),
            use_garch_sizing    = bool(d.get("use_garch_sizing",    False)),
            garch_m_vol_min     = float(d.get("garch_m_vol_min",    0.1)),
            garch_m_vol_max     = float(d.get("garch_m_vol_max",    2.0)),
            use_hmm             = bool(d.get("use_hmm",             False)),
            hmm_tau             = float(d.get("hmm_tau",            0.5)),
            use_meta            = bool(d.get("use_meta",            False)),
            meta_p0             = float(d.get("meta_p0",            0.5)),
        )

    def test_defaults_round_trip(self):
        original = QuantConfig()
        restored = self._from_dict(self._to_dict(original))
        assert original == restored

    def test_all_on_round_trip(self):
        original = QuantConfig(
            use_kalman=True, kalman_Q=1e-3, kalman_R=5e-2,
            use_garch_threshold=True, garch_gamma=1.5,
            garch_T_min_factor=0.4, garch_T_max_factor=2.5,
            use_garch_sizing=True, garch_m_vol_min=0.2, garch_m_vol_max=1.8,
            use_hmm=True, hmm_tau=0.65,
            use_meta=True, meta_p0=0.55,
        )
        restored = self._from_dict(self._to_dict(original))
        assert original == restored

    def test_empty_dict_gives_defaults(self):
        defaults  = QuantConfig()
        from_empty = self._from_dict({})
        assert from_empty == defaults

    def test_partial_dict_fills_missing_with_defaults(self):
        partial   = {"use_kalman": True, "kalman_Q": 1e-3}
        restored  = self._from_dict(partial)
        assert restored.use_kalman is True
        assert math.isclose(restored.kalman_Q, 1e-3)
        # Non-specified fields == defaults
        defaults = QuantConfig()
        assert math.isclose(restored.kalman_R, defaults.kalman_R)
        assert restored.use_hmm is False
