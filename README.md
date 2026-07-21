# Forex AI Bot

An AI-driven trading bot with a hybrid architecture. Defaults to trading
**Gold (XAUUSD)**, but works with any symbol your broker offers — just
change `SYMBOL` in `python/config.py` (and the pip-size/SL/TP flags, since
gold's "pip" of $0.01 behaves very differently from a forex pair's).

- **Python** trains a machine-learning model (RandomForest) on historical
  price data and generates BUY/SELL signals.
- **MQL5 Expert Advisor** (`AI_Signal_EA.mq5`, compiled to `.ex5`) runs
  inside the MetaTrader 5 terminal, reads those signals, and executes the
  actual trades.

The two sides talk through a small shared text file (a "bridge") since
MQL5 cannot call Python directly and the Python `MetaTrader5` package
cannot place orders when the terminal itself is closed.

```
python (ML brain)  --writes-->  ai_signal.txt  --reads-->  MQL5 EA (hands)
```

## Project layout

```
python/
  config.py            central configuration (symbol, paths, risk params)
  data_fetcher.py       pulls OHLC candles from MT5 or a local CSV
  features.py           technical-indicator feature engineering
  train_model.py        CLI to train and save the RandomForest model
  backtest.py            CLI to backtest the trained model on historical data
  model.py              loads the model and predicts a signal
  bridge.py             atomic read/write of the signal file
  signal_generator.py   live loop: predict -> write signal, on a timer
mql5/
  AI_Signal_EA.mq5       Expert Advisor source; compile this to .ex5
tests/                   pytest unit tests (no live MT5 connection needed)
data/                    put historical CSVs here for offline training
models/                  trained model.pkl is saved here
logs/                    optional log output
```

## Requirements

- Windows (or Wine) with **MetaTrader 5** installed and logged into a
  broker account — required for both live trading and the `MetaTrader5`
  Python package (it talks to the running terminal, it does not work
  standalone on Linux/macOS).
- Python 3.10+
- `pip install -r requirements.txt`

> Model training/testing itself (steps 1-2 below) works fine on any OS
> using a CSV of historical candles — only the *live* signal loop and the
> EA require a real MT5 terminal.

## 1. Get historical data

Either export candles from MT5 (`File > Save history` in the terminal, or
your own script) to a CSV with columns `time,open,high,low,close,tick_volume`,
or fetch directly from a running terminal — the `data_fetcher.py` module
supports both (`fetch_rates_from_csv` / `fetch_rates`).

## 2. Train the model

```bash
# From a CSV:
python -m python.train_model --csv data/XAUUSD_M15.csv --out models/model.pkl

# Or pull straight from a running MT5 terminal:
python -m python.train_model --symbol XAUUSD --timeframe M15 --bars 5000
```

This prints test-set accuracy/precision/recall and saves the trained model
to `models/model.pkl`. Re-run periodically as new data comes in — a forex
model's edge decays as market conditions shift.

## 3. Backtest before going live

```bash
# From a CSV, evaluated out-of-sample (last 20% of bars by default):
python -m python.backtest --csv data/XAUUSD_M15.csv

# Or against live history from MT5, saving per-trade results:
python -m python.backtest --symbol XAUUSD --timeframe M15 --bars 5000 \
    --trades-out trades.csv
```

`backtest.py` reuses the trained model to generate a signal for every bar,
then simulates one non-overlapping trade at a time: it enters at the
**next** bar's open after a signal (never the same bar, to avoid
look-ahead bias) and exits on whichever comes first — stop-loss,
take-profit, or the `--horizon` bar limit. It prints:

- `trades`, `win_rate`, `total_pips`, `avg_pips_per_trade`
- `max_drawdown_pips` — worst peak-to-trough equity drop, in pips
- `profit_factor` — gross profit / gross loss
- `best_trade_pips` / `worst_trade_pips`

Key flags:

| Flag | Meaning |
|---|---|
| `--test-size` | Fraction of the most recent bars to backtest on (default `0.2`, matching `train_model.py`'s train/test split so you're evaluating out-of-sample data). Set to `1.0` to run over everything — but that overlaps the training set and will look better than real performance. |
| `--pip-size` | `0.01` for gold (XAUUSD, default) and JPY pairs, `0.0001` for most other forex pairs |
| `--sl-pips` / `--tp-pips` | Same stop-loss/take-profit distances the EA uses. Gold's defaults (200/400 = $2.00/$4.00) are far wider than a forex pair's (e.g. 30/60) — tune both via backtesting, don't just copy forex values onto gold. |
| `--horizon` | Max bars to hold a trade before force-closing at the current close |
| `--min-confidence` | Signals below this confidence are treated as HOLD |

A backtest is not a guarantee of live results — it ignores spread/slippage
beyond the SL/TP levels and assumes instant fills at the open price. Treat
it as a sanity check, not proof of profitability.

## 4. Compile the Expert Advisor

`.ex5` is a compiled binary; it can only be produced by MetaEditor
(part of the MT5 terminal, Windows-only), not from this codebase directly:

1. Copy `mql5/AI_Signal_EA.mq5` into your terminal's
   `MQL5/Experts/` folder (in MetaEditor: **File > Open Data Folder**).
2. Open it in MetaEditor and press **F7** (Compile). This produces
   `AI_Signal_EA.ex5` next to the source file.
3. In MT5, drag the compiled EA from the Navigator panel onto a chart for
   the **same symbol** configured in `python/config.py` (`SYMBOL`).
4. In the EA's Inputs tab:
   - Leave `InpEnableTrading = false` at first — this runs the EA in a
     dry-run mode that only logs what it *would* do.
   - Once you've verified the logged decisions look sane, set
     `InpEnableTrading = true` to let it place real orders.
   - Make sure "Algo Trading" is enabled in the MT5 toolbar.

## 5. Run the live signal generator

```bash
python -m python.signal_generator
```

This connects to the running MT5 terminal, pulls the latest candles every
`POLL_INTERVAL_SECONDS`, runs the trained model, and writes the result to
the signal file in the terminal's shared `Common\Files` folder — where the
EA (via `FILE_COMMON`) reads it on its own timer.

Configuration (symbol, timeframe, poll interval, default lot size,
SL/TP in pips, minimum confidence to act on) lives in `python/config.py`
and can be overridden with environment variables of the same name.

## Signal file format

Plain `key=value` lines (MQL5 has no built-in JSON parser):

```
timestamp=2026-07-21T12:00:00Z
symbol=XAUUSD
action=BUY
confidence=0.72
lot_size=0.01
sl_pips=200
tp_pips=400
signal_id=1721563200000
```

`signal_id` is a millisecond timestamp the EA uses to detect a *new*
signal so it doesn't re-execute the same one on every timer tick.

## Running the tests

```bash
pip install -r requirements.txt
pytest
```

Tests use synthetic OHLC data and don't require MetaTrader5 or a live
connection.

## Risk warnings

- This is an educational/starter project, not a proven profitable
  strategy — the sample model predicts next-bar direction from a handful
  of technical indicators, which is a weak edge at best.
- Always start on a **demo account**. Watch the dry-run (`InpEnableTrading
  = false`) logs for at least a few days before enabling real orders.
- `InpMaxLotSize` and `InpMinConfidence` in the EA are safety caps —
  keep them conservative.
