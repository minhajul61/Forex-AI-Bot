import pytest

from python.bridge import next_signal_id, read_signal, write_signal


def make_signal(**overrides):
    signal = {
        "timestamp": "2026-07-21T12:00:00Z",
        "symbol": "EURUSD",
        "action": "BUY",
        "confidence": 0.75,
        "lot_size": 0.01,
        "sl_pips": 30,
        "tp_pips": 60,
        "signal_id": next_signal_id(),
    }
    signal.update(overrides)
    return signal


def test_write_and_read_round_trip(tmp_path):
    signal = make_signal()
    path = write_signal(signal, directory=str(tmp_path), filename="sig.txt")

    assert path == str(tmp_path / "sig.txt")

    read_back = read_signal(directory=str(tmp_path), filename="sig.txt")
    assert read_back["symbol"] == "EURUSD"
    assert read_back["action"] == "BUY"
    assert float(read_back["confidence"]) == 0.75
    assert int(read_back["signal_id"]) == signal["signal_id"]


def test_write_signal_missing_key_raises(tmp_path):
    signal = make_signal()
    del signal["action"]
    with pytest.raises(ValueError):
        write_signal(signal, directory=str(tmp_path), filename="sig.txt")


def test_write_signal_is_atomic_no_leftover_tmp(tmp_path):
    write_signal(make_signal(), directory=str(tmp_path), filename="sig.txt")
    leftover = list(tmp_path.glob("*.tmp-*"))
    assert leftover == []


def test_next_signal_id_increases():
    a = next_signal_id()
    b = next_signal_id()
    assert b >= a
