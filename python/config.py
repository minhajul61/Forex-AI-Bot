"""Central configuration for the Forex AI Bot Python side."""
import os

# --- MT5 connection (leave blank to use the already-logged-in terminal) ---
MT5_LOGIN = os.environ.get("MT5_LOGIN", "")
MT5_PASSWORD = os.environ.get("MT5_PASSWORD", "")
MT5_SERVER = os.environ.get("MT5_SERVER", "")
MT5_TERMINAL_PATH = os.environ.get("MT5_TERMINAL_PATH", "")

# --- Trading instrument ---
SYMBOL = os.environ.get("SYMBOL", "XAUUSD")  # Gold vs USD; check your broker's exact symbol name/suffix
TIMEFRAME = os.environ.get("TIMEFRAME", "M15")  # M1, M5, M15, M30, H1, H4, D1

# --- Data / model paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")

# --- Python <-> MQL5 EA bridge file ---
# This file must sit in the MT5 terminal's Common\Files folder so both the
# Python script and the EA (using FILE_COMMON) can read/write it.
# Get the real path at runtime via `mt5.terminal_info().commondata_path`.
SIGNAL_FILE_NAME = "ai_signal.txt"
BRIDGE_DIR = os.environ.get("BRIDGE_DIR", DATA_DIR)  # overridden to commondata_path in production

# --- Prediction loop ---
POLL_INTERVAL_SECONDS = int(os.environ.get("POLL_INTERVAL_SECONDS", "60"))
LOOKBACK_BARS = int(os.environ.get("LOOKBACK_BARS", "500"))

# --- Risk management defaults (used to populate the signal file) ---
# Gold (XAUUSD) moves in much bigger absolute increments than forex majors,
# so its SL/TP "pip" (= 0.01 price move, e.g. $0.01) distances need to be
# far wider. These are just a starting point — tune them with backtest.py
# for your timeframe before trading live.
DEFAULT_LOT_SIZE = float(os.environ.get("DEFAULT_LOT_SIZE", "0.01"))
DEFAULT_SL_PIPS = float(os.environ.get("DEFAULT_SL_PIPS", "200"))   # $2.00
DEFAULT_TP_PIPS = float(os.environ.get("DEFAULT_TP_PIPS", "400"))   # $4.00
MIN_CONFIDENCE = float(os.environ.get("MIN_CONFIDENCE", "0.60"))
