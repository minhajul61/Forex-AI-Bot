"""Wrapper around the trained scikit-learn model for loading and predicting."""
import os

import joblib
import numpy as np
import pandas as pd

from python.features import FEATURE_COLUMNS, add_features


class SignalModel:
    def __init__(self, estimator):
        self.estimator = estimator

    @classmethod
    def load(cls, path: str) -> "SignalModel":
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No trained model found at {path}. Run train_model.py first."
            )
        return cls(joblib.load(path))

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.estimator, path)

    def predict_latest(self, ohlc_df: pd.DataFrame) -> dict:
        """Compute features for the given OHLC history and predict a signal
        for the most recent (last) row.

        Returns dict with keys: action ("BUY"/"SELL"), confidence (0-1).
        """
        feat = add_features(ohlc_df)
        latest = feat.iloc[[-1]][FEATURE_COLUMNS]
        if latest.isna().any(axis=None):
            raise ValueError(
                "Not enough history to compute all indicators for the latest bar."
            )

        proba = self.estimator.predict_proba(latest)[0]
        up_prob = proba[1]
        action = "BUY" if up_prob >= 0.5 else "SELL"
        confidence = up_prob if action == "BUY" else 1 - up_prob
        return {"action": action, "confidence": float(confidence)}
