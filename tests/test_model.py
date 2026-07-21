from sklearn.ensemble import RandomForestClassifier

from python.features import FEATURE_COLUMNS, build_training_frame
from python.model import SignalModel


def _train_tiny_model(synthetic_ohlc):
    frame = build_training_frame(synthetic_ohlc, horizon=1)
    clf = RandomForestClassifier(n_estimators=20, max_depth=3, random_state=0)
    clf.fit(frame[FEATURE_COLUMNS], frame["label"])
    return SignalModel(clf)


def test_predict_latest_returns_valid_signal(synthetic_ohlc):
    model = _train_tiny_model(synthetic_ohlc)
    result = model.predict_latest(synthetic_ohlc)

    assert result["action"] in {"BUY", "SELL"}
    assert 0.0 <= result["confidence"] <= 1.0


def test_save_and_load_round_trip(tmp_path, synthetic_ohlc):
    model = _train_tiny_model(synthetic_ohlc)
    path = str(tmp_path / "model.pkl")
    model.save(path)

    loaded = SignalModel.load(path)
    result = loaded.predict_latest(synthetic_ohlc)
    assert result["action"] in {"BUY", "SELL"}


def test_load_missing_model_raises(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError):
        SignalModel.load(str(tmp_path / "does_not_exist.pkl"))
