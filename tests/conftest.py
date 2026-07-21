import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_ohlc() -> pd.DataFrame:
    """Deterministic random-walk OHLC data, long enough for all indicator
    warm-up windows (max window used is 50)."""
    rng = np.random.default_rng(seed=42)
    n = 400
    close = 1.1000 + np.cumsum(rng.normal(0, 0.0005, n))
    high = close + rng.uniform(0, 0.0004, n)
    low = close - rng.uniform(0, 0.0004, n)
    open_ = close + rng.normal(0, 0.0002, n)
    volume = rng.integers(50, 500, n)

    return pd.DataFrame({
        "time": pd.date_range("2026-01-01", periods=n, freq="15min"),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "tick_volume": volume,
    })
