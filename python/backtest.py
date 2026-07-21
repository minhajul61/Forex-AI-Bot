"""Backtest the trained ML signal model against historical OHLC data.

Simulates one trade at a time: a BUY/SELL signal opens a position at the
*next* bar's open (never the same bar the signal was computed on), which
is then closed at whichever comes first — stop-loss, take-profit, or the
`--horizon` bar limit. This mirrors how the live EA acts on a signal.

Usage:
    # Backtest on a local CSV, out-of-sample (last 20% of bars by default):
    python -m python.backtest --csv data/XAUUSD_M15.csv

    # Backtest using history pulled from a running MT5 terminal:
    python -m python.backtest --symbol XAUUSD --timeframe M15 --bars 5000

    # Save the per-trade results for further analysis:
    python -m python.backtest --csv data/XAUUSD_M15.csv --trades-out trades.csv

    # Forex pairs use a much smaller pip size than gold:
    python -m python.backtest --csv data/EURUSD_M15.csv --pip-size 0.0001 \
        --sl-pips 30 --tp-pips 60
"""
import argparse
import json

import numpy as np
import pandas as pd

from python import config
from python.data_fetcher import load_ohlc
from python.features import FEATURE_COLUMNS, add_features
from python.model import SignalModel


def generate_signals(df: pd.DataFrame, model: SignalModel, min_confidence: float) -> pd.DataFrame:
    """Vectorized signal generation for every bar with a full feature window.
    Returns a frame indexed the same as `df`, with action/confidence columns."""
    feat = add_features(df)
    valid = feat.dropna(subset=FEATURE_COLUMNS).copy()

    up_prob = model.estimator.predict_proba(valid[FEATURE_COLUMNS])[:, 1]
    valid["confidence"] = np.where(up_prob >= 0.5, up_prob, 1 - up_prob)
    valid["action"] = np.where(up_prob >= 0.5, "BUY", "SELL")
    valid.loc[valid["confidence"] < min_confidence, "action"] = "HOLD"

    return valid[["action", "confidence"]]


def simulate(df: pd.DataFrame, signals: pd.DataFrame, horizon: int, pip: float,
             sl_pips: float, tp_pips: float) -> list:
    """Walk through `signals` in order, opening one non-overlapping trade per
    actionable signal and closing it on SL, TP, or the horizon bar limit."""
    trades = []
    blocked_until = -1
    n = len(df)

    for idx in sorted(signals.index):
        if idx <= blocked_until:
            continue

        action = signals.at[idx, "action"]
        if action == "HOLD":
            continue

        entry_idx = idx + 1
        if entry_idx >= n:
            break

        direction = 1 if action == "BUY" else -1
        entry_price = df.at[entry_idx, "open"]
        sl_price = entry_price - direction * sl_pips * pip if sl_pips > 0 else None
        tp_price = entry_price + direction * tp_pips * pip if tp_pips > 0 else None
        exit_limit = min(entry_idx + horizon, n - 1)

        exit_idx = exit_limit
        exit_price = df.at[exit_limit, "close"]
        exit_reason = "HORIZON"

        for j in range(entry_idx, exit_limit + 1):
            high, low = df.at[j, "high"], df.at[j, "low"]
            hit_sl = sl_price is not None and (
                (direction > 0 and low <= sl_price) or (direction < 0 and high >= sl_price)
            )
            hit_tp = tp_price is not None and (
                (direction > 0 and high >= tp_price) or (direction < 0 and low <= tp_price)
            )
            # If both SL and TP fall inside the same bar's range we can't know
            # which was touched first from OHLC alone, so assume the worse
            # outcome (SL) for a conservative estimate.
            if hit_sl:
                exit_idx, exit_price, exit_reason = j, sl_price, "SL"
                break
            if hit_tp:
                exit_idx, exit_price, exit_reason = j, tp_price, "TP"
                break

        pips = direction * (exit_price - entry_price) / pip
        trades.append({
            "entry_time": str(df.at[entry_idx, "time"]),
            "exit_time": str(df.at[exit_idx, "time"]),
            "direction": action,
            "confidence": round(float(signals.at[idx, "confidence"]), 4),
            "entry_price": entry_price,
            "exit_price": exit_price,
            "exit_reason": exit_reason,
            "pips": round(float(pips), 1),
        })
        blocked_until = exit_idx

    return trades


def summarize(trades: list) -> dict:
    if not trades:
        return {"trades": 0}

    pips = np.array([t["pips"] for t in trades], dtype=float)
    wins = pips[pips > 0]
    losses = pips[pips <= 0]
    equity = np.cumsum(pips)
    drawdown = np.maximum.accumulate(equity) - equity
    gross_loss = abs(losses.sum())

    return {
        "trades": len(trades),
        "win_rate": round(len(wins) / len(trades), 4),
        "total_pips": round(float(pips.sum()), 1),
        "avg_pips_per_trade": round(float(pips.mean()), 2),
        "max_drawdown_pips": round(float(drawdown.max()), 1),
        "profit_factor": round(float(wins.sum() / gross_loss), 2) if gross_loss > 0 else None,
        "best_trade_pips": round(float(pips.max()), 1),
        "worst_trade_pips": round(float(pips.min()), 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Backtest the AI forex signal model")
    parser.add_argument("--csv", help="Path to a local OHLC CSV file")
    parser.add_argument("--symbol", default=config.SYMBOL)
    parser.add_argument("--timeframe", default=config.TIMEFRAME)
    parser.add_argument("--bars", type=int, default=5000)
    parser.add_argument("--model", default=config.MODEL_PATH)
    parser.add_argument("--horizon", type=int, default=1,
                         help="Max bars to hold a trade if SL/TP isn't hit first")
    parser.add_argument("--pip-size", type=float, default=0.01,
                         help="0.01 for gold (XAUUSD) and JPY pairs, 0.0001 for most other forex pairs")
    parser.add_argument("--sl-pips", type=float, default=config.DEFAULT_SL_PIPS)
    parser.add_argument("--tp-pips", type=float, default=config.DEFAULT_TP_PIPS)
    parser.add_argument("--min-confidence", type=float, default=config.MIN_CONFIDENCE)
    parser.add_argument("--test-size", type=float, default=0.2,
                         help="Fraction of the most recent bars to backtest on, "
                              "kept out-of-sample from training. Use 1.0 to run "
                              "over all data (will overstate performance if it "
                              "overlaps the training set).")
    parser.add_argument("--trades-out", help="Optional path to save per-trade results as CSV")
    args = parser.parse_args()

    if not (0 < args.test_size <= 1.0):
        raise ValueError("--test-size must be in (0, 1.0]")

    df = load_ohlc(csv_path=args.csv, symbol=args.symbol,
                    timeframe=args.timeframe, bars=args.bars)

    if args.test_size < 1.0:
        split_at = int(len(df) * (1 - args.test_size))
        df = df.iloc[split_at:].reset_index(drop=True)
        print(f"Backtesting on the most recent {len(df)} bars "
              f"(test_size={args.test_size}, out-of-sample)")
    else:
        print("WARNING: --test-size 1.0 backtests over data that may overlap "
              "the model's training set; results will look better than reality.")

    model = SignalModel.load(args.model)
    signals = generate_signals(df, model, args.min_confidence)
    trades = simulate(df, signals, args.horizon, args.pip_size, args.sl_pips, args.tp_pips)
    stats = summarize(trades)

    print(json.dumps(stats, indent=2))

    if args.trades_out and trades:
        pd.DataFrame(trades).to_csv(args.trades_out, index=False)
        print(f"Saved {len(trades)} trades to {args.trades_out}")


if __name__ == "__main__":
    main()
