"""Train the RandomForest signal model.

Usage:
    # Train from a local CSV (time, open, high, low, close, tick_volume):
    python -m python.train_model --csv data/XAUUSD_M15.csv

    # Train from live history pulled from a running MT5 terminal:
    python -m python.train_model --symbol XAUUSD --timeframe M15 --bars 5000
"""
import argparse

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from python import config
from python.data_fetcher import load_ohlc
from python.features import FEATURE_COLUMNS, build_training_frame
from python.model import SignalModel


def main():
    parser = argparse.ArgumentParser(description="Train the AI forex signal model")
    parser.add_argument("--csv", help="Path to a local OHLC CSV file")
    parser.add_argument("--symbol", default=config.SYMBOL)
    parser.add_argument("--timeframe", default=config.TIMEFRAME)
    parser.add_argument("--bars", type=int, default=5000)
    parser.add_argument("--horizon", type=int, default=1,
                         help="How many bars ahead to predict direction for")
    parser.add_argument("--out", default=config.MODEL_PATH)
    args = parser.parse_args()

    raw = load_ohlc(csv_path=args.csv, symbol=args.symbol,
                     timeframe=args.timeframe, bars=args.bars)
    frame = build_training_frame(raw, horizon=args.horizon)

    X = frame[FEATURE_COLUMNS]
    y = frame["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=20,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print(f"Test accuracy: {accuracy_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds, target_names=["DOWN", "UP"]))

    SignalModel(clf).save(args.out)
    print(f"Model saved to {args.out}")


if __name__ == "__main__":
    main()
