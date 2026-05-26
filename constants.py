from enum import Enum

# ── Data Fetching ────────────────────────────────────────────────────────────
WARMUP_CANDLES   = 250   # extra candles prepended for indicator warm-up
MIN_FETCH_CANDLES = 500  # floor for every batch request
MAX_FETCH_THREADS = 8    # max parallel threads in get_prices_batch

# ── Timeframe → minutes mapping (shared across engine & charts) ──────────────
TF_MINUTES = {
    "1":   1,
    "5":   5,
    "15":  15,
    "30":  30,
    "60":  60,
    "240": 240,
    "D":   1440,
    "W":   10080,
    "M":   43200,
}

# ── Trade state identifiers ───────────────────────────────────────────────────
class TradeState(str, Enum):
    NONE    = "NONE"
    IN_BULL = "IN_BULL"
    IN_BEAR = "IN_BEAR"

# ── UI color palette ─────────────────────────────────────────────────────────
COLOR_BULL    = "#28a745"
COLOR_BEAR    = "#dc3545"
COLOR_NEUTRAL = "gray"
COLOR_ADX     = "#17a2b8"
COLOR_WAIT    = "#6c757d"

BG_BULL = "#0d2818"
BG_BEAR = "#2d0a0a"
BG_NONE = "#1e1e1e"

# ── ML signal confidence filter ───────────────────────────────────────────────
ML_CONFIDENCE = 0.60   # minimum predicted probability to allow ALIGN notification
