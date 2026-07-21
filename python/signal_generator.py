"""Live loop: pulls recent price history from MT5, runs the trained ML model,
and writes the resulting signal to the bridge file the MQL5 EA reads from.

Run with: python -m python.signal_generator
"""
import logging
import time

from python import config
from python.bridge import next_signal_id, write_signal
from python.data_fetcher import connect, disconnect, fetch_rates, get_common_data_path
from python.model import SignalModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("signal_generator")


def build_signal(action: str, confidence: float) -> dict:
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "symbol": config.SYMBOL,
        "action": action,
        "confidence": round(confidence, 4),
        "lot_size": config.DEFAULT_LOT_SIZE,
        "sl_pips": config.DEFAULT_SL_PIPS,
        "tp_pips": config.DEFAULT_TP_PIPS,
        "signal_id": next_signal_id(),
    }


def run() -> None:
    model = SignalModel.load(config.MODEL_PATH)

    connect()
    try:
        bridge_dir = get_common_data_path()
        log.info("Writing signals to %s/%s", bridge_dir, config.SIGNAL_FILE_NAME)

        while True:
            try:
                df = fetch_rates(config.SYMBOL, config.TIMEFRAME, config.LOOKBACK_BARS)
                result = model.predict_latest(df)

                action = result["action"]
                confidence = result["confidence"]
                if confidence < config.MIN_CONFIDENCE:
                    action = "HOLD"

                signal = build_signal(action, confidence)
                write_signal(signal, directory=bridge_dir)
                log.info("Signal: %s (confidence=%.2f)", action, confidence)
            except Exception:
                log.exception("Error while generating signal; will retry next cycle")

            time.sleep(config.POLL_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        log.info("Stopped by user")
    finally:
        disconnect()


if __name__ == "__main__":
    run()
