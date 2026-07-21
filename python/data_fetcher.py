"""Fetches OHLC price data either live from a running MT5 terminal or from a
local CSV file (useful for training/testing without a live MT5 connection,
since the MetaTrader5 package only runs alongside the Windows terminal)."""
import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:  # pragma: no cover - MetaTrader5 is Windows-only
    mt5 = None

from python import config

_TIMEFRAME_MAP = {}
if mt5 is not None:
    _TIMEFRAME_MAP = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }


class MT5ConnectionError(RuntimeError):
    pass


def connect():
    """Initialize connection to the local MT5 terminal."""
    if mt5 is None:
        raise MT5ConnectionError(
            "MetaTrader5 package is not available. Install it and run this "
            "on a machine with an MT5 terminal installed (Windows, or Wine)."
        )

    kwargs = {}
    if config.MT5_TERMINAL_PATH:
        kwargs["path"] = config.MT5_TERMINAL_PATH

    if not mt5.initialize(**kwargs):
        raise MT5ConnectionError(f"mt5.initialize() failed: {mt5.last_error()}")

    if config.MT5_LOGIN and config.MT5_PASSWORD and config.MT5_SERVER:
        authorized = mt5.login(
            login=int(config.MT5_LOGIN),
            password=config.MT5_PASSWORD,
            server=config.MT5_SERVER,
        )
        if not authorized:
            raise MT5ConnectionError(f"mt5.login() failed: {mt5.last_error()}")

    return True


def disconnect():
    if mt5 is not None:
        mt5.shutdown()


def get_common_data_path() -> str:
    """Path to the terminal's shared Common\\Files folder, where the EA and
    this Python bot exchange the signal file."""
    if mt5 is None:
        raise MT5ConnectionError("MetaTrader5 package is not available.")
    info = mt5.terminal_info()
    if info is None:
        raise MT5ConnectionError("Could not read terminal_info(); is MT5 connected?")
    return info.commondata_path


def fetch_rates(symbol: str, timeframe: str, n_bars: int) -> pd.DataFrame:
    """Fetch the most recent `n_bars` candles for `symbol` from the live
    MT5 terminal."""
    if mt5 is None:
        raise MT5ConnectionError(
            "MetaTrader5 package is not available. Use fetch_rates_from_csv "
            "for offline training instead."
        )
    tf = _TIMEFRAME_MAP.get(timeframe.upper())
    if tf is None:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    rates = mt5.copy_rates_from_pos(symbol, tf, 0, n_bars)
    if rates is None or len(rates) == 0:
        raise MT5ConnectionError(f"copy_rates_from_pos returned no data: {mt5.last_error()}")

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df[["time", "open", "high", "low", "close", "tick_volume"]]


def fetch_rates_from_csv(path: str) -> pd.DataFrame:
    """Load OHLC data from a CSV file with columns:
    time, open, high, low, close, tick_volume."""
    df = pd.read_csv(path, parse_dates=["time"])
    required = {"time", "open", "high", "low", "close", "tick_volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    return df.sort_values("time").reset_index(drop=True)


def load_ohlc(csv_path: str = None, symbol: str = None, timeframe: str = None,
              bars: int = 5000) -> pd.DataFrame:
    """Convenience wrapper shared by the training and backtesting CLIs:
    load from `csv_path` if given, otherwise pull `bars` candles for
    `symbol`/`timeframe` from a running MT5 terminal."""
    if csv_path:
        return fetch_rates_from_csv(csv_path)
    connect()
    try:
        return fetch_rates(symbol, timeframe, bars)
    finally:
        disconnect()
