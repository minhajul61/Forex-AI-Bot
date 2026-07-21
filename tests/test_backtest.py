import pandas as pd

from python.backtest import simulate, summarize


def _base_df():
    return pd.DataFrame({
        "time": pd.date_range("2026-01-01", periods=5, freq="15min"),
        "open": [1.1000] * 5,
    })


def test_simulate_hits_take_profit():
    df = _base_df()
    df["high"] = [1.1000, 1.1000, 1.1100, 1.1000, 1.1000]
    df["low"] = [1.1000, 1.1000, 1.0990, 1.1000, 1.1000]
    df["close"] = [1.1000, 1.1000, 1.1050, 1.1000, 1.1000]
    signals = pd.DataFrame({"action": ["BUY"], "confidence": [0.9]}, index=[0])

    trades = simulate(df, signals, horizon=3, pip=0.0001, sl_pips=30, tp_pips=50)

    assert len(trades) == 1
    assert trades[0]["exit_reason"] == "TP"
    assert trades[0]["pips"] > 0


def test_simulate_hits_stop_loss():
    df = _base_df()
    df["high"] = [1.1000, 1.1000, 1.1005, 1.1000, 1.1000]
    df["low"] = [1.1000, 1.1000, 1.0960, 1.1000, 1.1000]
    df["close"] = [1.1000, 1.1000, 1.0970, 1.1000, 1.1000]
    signals = pd.DataFrame({"action": ["BUY"], "confidence": [0.9]}, index=[0])

    trades = simulate(df, signals, horizon=3, pip=0.0001, sl_pips=30, tp_pips=50)

    assert trades[0]["exit_reason"] == "SL"
    assert trades[0]["pips"] < 0


def test_simulate_horizon_exit_when_no_sl_tp_hit():
    df = _base_df()
    df["high"] = [1.1000, 1.1000, 1.1010, 1.1005, 1.1000]
    df["low"] = [1.1000, 1.1000, 1.0995, 1.0998, 1.1000]
    df["close"] = [1.1000, 1.1000, 1.1005, 1.1002, 1.1000]
    signals = pd.DataFrame({"action": ["BUY"], "confidence": [0.9]}, index=[0])

    trades = simulate(df, signals, horizon=2, pip=0.0001, sl_pips=30, tp_pips=50)

    assert trades[0]["exit_reason"] == "HORIZON"


def test_simulate_skips_hold_signals():
    df = _base_df()
    df["high"] = [1.1000] * 5
    df["low"] = [1.1000] * 5
    df["close"] = [1.1000] * 5
    signals = pd.DataFrame({"action": ["HOLD"], "confidence": [0.4]}, index=[0])

    trades = simulate(df, signals, horizon=2, pip=0.0001, sl_pips=30, tp_pips=50)

    assert trades == []


def test_simulate_blocks_overlapping_signals():
    df = pd.DataFrame({
        "time": pd.date_range("2026-01-01", periods=6, freq="15min"),
        "open": [1.1000] * 6,
        "high": [1.1000] * 6,
        "low": [1.1000] * 6,
        "close": [1.1000] * 6,
    })
    # Two BUY signals at idx 0 and idx 1; the second falls inside the
    # first trade's holding window and should be skipped.
    signals = pd.DataFrame(
        {"action": ["BUY", "BUY"], "confidence": [0.9, 0.9]}, index=[0, 1]
    )

    trades = simulate(df, signals, horizon=3, pip=0.0001, sl_pips=30, tp_pips=50)

    assert len(trades) == 1


def test_summarize_empty():
    assert summarize([]) == {"trades": 0}


def test_summarize_basic_metrics():
    trades = [
        {"pips": 10.0}, {"pips": -5.0}, {"pips": 20.0}, {"pips": -10.0},
    ]
    stats = summarize(trades)

    assert stats["trades"] == 4
    assert stats["win_rate"] == 0.5
    assert stats["total_pips"] == 15.0
    assert stats["profit_factor"] == round(30.0 / 15.0, 2)
    assert stats["max_drawdown_pips"] >= 0
