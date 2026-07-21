"""Technical-indicator feature engineering for the ML signal model."""
import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD, SMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands

FEATURE_COLUMNS = [
    "sma_10", "sma_50", "ema_10", "ema_50",
    "rsi_14", "macd", "macd_signal", "macd_diff",
    "bb_width", "bb_pct", "atr_14", "return_1", "return_5",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Given a DataFrame with open/high/low/close columns, return a copy with
    technical-indicator feature columns appended."""
    out = df.copy()
    close, high, low = out["close"], out["high"], out["low"]

    out["sma_10"] = SMAIndicator(close, window=10).sma_indicator()
    out["sma_50"] = SMAIndicator(close, window=50).sma_indicator()
    out["ema_10"] = EMAIndicator(close, window=10).ema_indicator()
    out["ema_50"] = EMAIndicator(close, window=50).ema_indicator()

    out["rsi_14"] = RSIIndicator(close, window=14).rsi()

    macd = MACD(close)
    out["macd"] = macd.macd()
    out["macd_signal"] = macd.macd_signal()
    out["macd_diff"] = macd.macd_diff()

    bb = BollingerBands(close, window=20, window_dev=2)
    bb_high, bb_low = bb.bollinger_hband(), bb.bollinger_lband()
    out["bb_width"] = (bb_high - bb_low) / close
    out["bb_pct"] = (close - bb_low) / (bb_high - bb_low)

    out["atr_14"] = AverageTrueRange(high, low, close, window=14).average_true_range()

    out["return_1"] = close.pct_change(1)
    out["return_5"] = close.pct_change(5)

    return out


def make_labels(df: pd.DataFrame, horizon: int = 1) -> pd.Series:
    """Binary label: 1 if close price `horizon` bars ahead is higher than the
    current close, else 0. Used only for training, not live inference."""
    future_close = df["close"].shift(-horizon)
    return (future_close > df["close"]).astype(int)


def build_training_frame(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Add features + label and drop rows with NaNs (indicator warm-up and
    the final `horizon` rows with no future price)."""
    feat = add_features(df)
    feat["label"] = make_labels(feat, horizon=horizon)
    feat = feat.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return feat
