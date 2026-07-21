"""File-based bridge between the Python signal generator and the MQL5 EA.

MQL5 has no built-in JSON parser, so the signal file uses a simple
`key=value` per line text format that the EA can parse with StringSplit.
Writes are atomic (write to a temp file, then rename) so the EA never reads
a half-written file.
"""
import os
import time

from python import config

REQUIRED_KEYS = [
    "timestamp", "symbol", "action", "confidence",
    "lot_size", "sl_pips", "tp_pips", "signal_id",
]


def signal_path(directory: str = None, filename: str = None) -> str:
    directory = directory or config.BRIDGE_DIR
    filename = filename or config.SIGNAL_FILE_NAME
    return os.path.join(directory, filename)


def write_signal(signal: dict, directory: str = None, filename: str = None) -> str:
    """Write a signal dict to the bridge file atomically. Returns the path
    written to."""
    missing = set(REQUIRED_KEYS) - set(signal)
    if missing:
        raise ValueError(f"Signal is missing required keys: {missing}")

    path = signal_path(directory, filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp-{os.getpid()}"

    lines = [f"{key}={signal[key]}" for key in REQUIRED_KEYS]
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    os.replace(tmp_path, path)  # atomic on POSIX and Windows
    return path


def read_signal(directory: str = None, filename: str = None) -> dict:
    """Read and parse the bridge file back into a dict (mainly for tests /
    debugging; the live EA parses the file itself in MQL5)."""
    path = signal_path(directory, filename)
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    signal = {}
    for line in lines:
        key, _, value = line.partition("=")
        signal[key] = value

    missing = set(REQUIRED_KEYS) - set(signal)
    if missing:
        raise ValueError(f"Signal file is missing required keys: {missing}")
    return signal


def next_signal_id() -> int:
    """Millisecond timestamp used as a monotonically increasing signal id so
    the EA can tell a new signal apart from one it already executed."""
    return int(time.time() * 1000)
