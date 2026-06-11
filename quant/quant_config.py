"""
quant_config.py
===============
Single source of truth for all quant-overlay flags and parameters.

Loaded by engine.py, risk_manager.py, and the UI.  Every model flag and param
lives here; downstream modules convert to their internal config types via the
provided helpers.  All flags default False → behaviour byte-identical to the
pre-Phase-E baseline.

Phase mapping
-------------
A  GARCH volatility targeting — use_vol_targeting, target_vol
B  Meta-labeling filter/sizer — use_meta, p0, p_skip
C  HMM regime gate           — use_hmm_gate, tau
D  Kalman S-score smoother   — use_kalman, Q, R

Global
------
size_floor  — minimum combined position-size multiplier after all scaling
"""

from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from quant_overlay import QuantConfig
    from vol_targeting import VolTargetConfig

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_JSON_PATH = _PROJECT_ROOT / "quant_config.json"


# ── Master config ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class QuantBotConfig:
    """Per-strategy quant overlay configuration.

    All flags default False so the overlay is a no-op until a phase is
    activated.  Persisted to/from quant_config.json via from_json/to_json.

    Parameters
    ----------
    use_vol_targeting : Enable GARCH/rolling-std inverse-vol position sizing.
    target_vol        : Per-bar return vol (%) at which m_vol == 1.0.
    use_meta          : Enable meta-labeling graded sizing factor.
    p0                : Calibration floor; f(p) = clamp((p-p0)/(1-p0), 0, 1).
    p_skip            : Extreme floor; skip trade when p_meta < p_skip (0 = off).
    use_hmm_gate      : Enable HMM hard gate + graded regime factor.
    tau               : Minimum P_trend to pass the hard gate.
    use_kalman        : Enable Kalman smoother on the S-score.
    Q                 : Kalman process-noise variance.
    R                 : Kalman observation-noise variance.
    size_floor        : Minimum combined sizing multiplier (applied last).
    """

    # Phase A — GARCH vol targeting
    use_vol_targeting: bool  = False
    target_vol:        float = 1.0

    # Phase B — Meta-labeling
    use_meta:          bool  = False
    p0:                float = 0.5
    p_skip:            float = 0.0

    # Phase C — HMM regime
    use_hmm_gate:      bool  = False
    tau:               float = 0.5

    # Phase D — Kalman smoother
    use_kalman:        bool  = False
    Q:                 float = 1e-4
    R:                 float = 1e-2

    # Global
    size_floor:        float = 0.1

    # ── Conversions ────────────────────────────────────────────────────────────

    def to_quant_config(self) -> "QuantConfig":
        """Convert to QuantConfig for use with QuantOverlay.

        GARCH adaptive threshold flags are left at their defaults;
        only the vol-sizing and gate flags from this config are applied.
        """
        from quant_overlay import QuantConfig  # deferred — avoids circular import
        return QuantConfig(
            use_kalman        = self.use_kalman,
            kalman_Q          = self.Q,
            kalman_R          = self.R,
            use_garch_sizing  = self.use_vol_targeting,
            garch_m_vol_min   = self.size_floor,
            use_hmm           = self.use_hmm_gate,
            hmm_tau           = self.tau,
            use_meta          = self.use_meta,
            meta_p0           = self.p0,
            meta_p_skip       = self.p_skip,
        )

    def to_vol_target_config(self) -> "VolTargetConfig":
        """Convert to VolTargetConfig for VolatilityTargetSizer."""
        from vol_targeting import VolTargetConfig  # deferred
        return VolTargetConfig(
            target_volatility = self.target_vol,
            min_multiplier    = self.size_floor,
        )

    # ── Serialisation ──────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: Union[str, Path] = _DEFAULT_JSON_PATH) -> None:
        p = Path(path)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        logger.info("quant_config: saved to %s", p)

    @classmethod
    def from_dict(cls, d: dict) -> "QuantBotConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def from_json(
        cls, path: Union[str, Path] = _DEFAULT_JSON_PATH
    ) -> "QuantBotConfig":
        p = Path(path)
        if not p.exists():
            logger.debug("quant_config: %s not found — using defaults (all OFF).", p)
            return cls()
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("quant_config: could not read %s (%s) — using defaults.", p, exc)
            return cls()
        cfg = cls.from_dict(d)
        logger.info(
            "quant_config: loaded — A=%s B=%s C=%s D=%s floor=%.2f",
            cfg.use_vol_targeting, cfg.use_meta, cfg.use_hmm_gate,
            cfg.use_kalman, cfg.size_floor,
        )
        return cfg


# ── Predefined ablation configs (Phase E2) ────────────────────────────────────

ABLATION_NONE  = QuantBotConfig()                                           # baseline
ABLATION_A     = QuantBotConfig(use_vol_targeting=True)                     # +GARCH
ABLATION_AB    = QuantBotConfig(use_vol_targeting=True, use_meta=True)      # +Meta
ABLATION_ABC   = QuantBotConfig(                                            # +HMM
    use_vol_targeting=True, use_meta=True, use_hmm_gate=True)
ABLATION_ABCD  = QuantBotConfig(                                            # +Kalman
    use_vol_targeting=True, use_meta=True, use_hmm_gate=True, use_kalman=True)

ABLATION_CONFIGS: list[tuple[str, QuantBotConfig]] = [
    ("none",    ABLATION_NONE),
    ("A",       ABLATION_A),
    ("A+B",     ABLATION_AB),
    ("A+B+C",   ABLATION_ABC),
    ("A+B+C+D", ABLATION_ABCD),
]


# ── Self-test ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    # 1. Defaults are all-OFF
    cfg = QuantBotConfig()
    assert not cfg.use_vol_targeting
    assert not cfg.use_meta
    assert not cfg.use_hmm_gate
    assert not cfg.use_kalman
    print("Test 1 PASS: all flags default False")

    # 2. to_quant_config() round-trips correctly
    from quant_overlay import QuantConfig
    qc = cfg.to_quant_config()
    assert isinstance(qc, QuantConfig)
    assert not qc.use_kalman
    assert not qc.use_garch_sizing
    assert not qc.use_hmm
    assert not qc.use_meta
    print("Test 2 PASS: to_quant_config() all-OFF -> QuantConfig all-OFF")

    # 3. Full config maps every flag
    full = QuantBotConfig(
        use_vol_targeting=True, target_vol=1.5,
        use_meta=True, p0=0.55, p_skip=0.3,
        use_hmm_gate=True, tau=0.6,
        use_kalman=True, Q=0.002, R=0.05,
        size_floor=0.15,
    )
    qcf = full.to_quant_config()
    assert qcf.use_garch_sizing
    assert qcf.garch_m_vol_min == 0.15
    assert qcf.use_meta
    assert qcf.meta_p0 == 0.55
    assert qcf.meta_p_skip == 0.3
    assert qcf.use_hmm
    assert qcf.hmm_tau == 0.6
    assert qcf.use_kalman
    assert qcf.kalman_Q == 0.002
    assert qcf.kalman_R == 0.05
    print("Test 3 PASS: full config maps all params correctly")

    # 4. from_dict / to_dict round-trip
    d = full.to_dict()
    restored = QuantBotConfig.from_dict(d)
    assert restored == full
    print("Test 4 PASS: from_dict(to_dict()) round-trip")

    # 5. from_dict ignores unknown keys
    d2 = {**d, "unknown_key": "boom"}
    restored2 = QuantBotConfig.from_dict(d2)
    assert restored2 == full
    print("Test 5 PASS: from_dict ignores unknown keys")

    # 6. Ablation constants are defined and distinct
    names = [n for n, _ in ABLATION_CONFIGS]
    assert names == ["none", "A", "A+B", "A+B+C", "A+B+C+D"]
    assert ABLATION_NONE.use_vol_targeting is False
    assert ABLATION_A.use_vol_targeting is True and ABLATION_A.use_meta is False
    assert ABLATION_AB.use_meta is True and ABLATION_AB.use_hmm_gate is False
    assert ABLATION_ABC.use_hmm_gate is True and ABLATION_ABC.use_kalman is False
    assert ABLATION_ABCD.use_kalman is True
    print("Test 6 PASS: ablation constants are correct")

    # 7. to_vol_target_config maps target_vol and size_floor
    from vol_targeting import VolTargetConfig
    vtc = full.to_vol_target_config()
    assert isinstance(vtc, VolTargetConfig)
    assert vtc.target_volatility == 1.5
    assert vtc.min_multiplier == 0.15
    print("Test 7 PASS: to_vol_target_config() maps correctly")

    print("\nAll quant_config self-tests PASSED.")
    sys.exit(0)
