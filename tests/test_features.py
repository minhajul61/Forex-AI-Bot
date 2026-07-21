import numpy as np

from python.features import FEATURE_COLUMNS, add_features, build_training_frame, make_labels


def test_add_features_creates_all_expected_columns(synthetic_ohlc):
    feat = add_features(synthetic_ohlc)
    for col in FEATURE_COLUMNS:
        assert col in feat.columns


def test_add_features_preserves_row_count(synthetic_ohlc):
    feat = add_features(synthetic_ohlc)
    assert len(feat) == len(synthetic_ohlc)


def test_make_labels_is_binary(synthetic_ohlc):
    labels = make_labels(synthetic_ohlc, horizon=1)
    non_null = labels.dropna()
    assert set(non_null.unique()) <= {0, 1}


def test_build_training_frame_drops_nans(synthetic_ohlc):
    frame = build_training_frame(synthetic_ohlc, horizon=1)
    assert not frame[FEATURE_COLUMNS + ["label"]].isna().any(axis=None)
    assert len(frame) < len(synthetic_ohlc)  # warm-up + horizon rows dropped
    assert set(frame["label"].unique()) <= {0, 1}


def test_build_training_frame_has_no_inf(synthetic_ohlc):
    frame = build_training_frame(synthetic_ohlc, horizon=1)
    assert np.isfinite(frame[FEATURE_COLUMNS].to_numpy()).all()
