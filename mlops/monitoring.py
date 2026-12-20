"""Monitoring: a counter, a gauge and a latency distribution, plus structured JSON-lines prediction logs.

Logs never contain the raw request body, personal data or keys: only timestamp, model version, endpoint,
the prediction, a confidence value and the latency in milliseconds.
"""
import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs" / "predictions.jsonl"


class Counter:
    """Monotonic counter (total predictions, total errors)."""

    def __init__(self):
        self.value = 0

    def inc(self, n=1):
        self.value += n


class FlagShareGauge:
    """Gauge: share of the last `window` cancel-risk predictions that were flagged."""

    def __init__(self, window=100):
        self.buf = deque(maxlen=window)

    def observe(self, flagged):
        self.buf.append(int(bool(flagged)))

    @property
    def value(self):
        return float(sum(self.buf) / len(self.buf)) if self.buf else 0.0


class LatencyDistribution:
    """Keeps every latency (ms) so percentiles can be reported."""

    def __init__(self):
        self.values = []

    def observe(self, ms):
        self.values.append(float(ms))

    def percentile(self, q):
        return float(np.percentile(self.values, q)) if self.values else 0.0


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.predictions = Counter()
        self.errors = Counter()
        self.flagged_share = FlagShareGauge(100)
        self.latency = LatencyDistribution()
        self.by_endpoint = {}

    def record(self, endpoint, latency_ms, flagged=None):
        with self.lock:
            self.predictions.inc()
            self.latency.observe(latency_ms)
            self.by_endpoint[endpoint] = self.by_endpoint.get(endpoint, 0) + 1
            if flagged is not None:
                self.flagged_share.observe(flagged)

    def error(self):
        with self.lock:
            self.errors.inc()

    def snapshot(self):
        d = self.latency
        return {"total_predictions": self.predictions.value, "total_errors": self.errors.value,
                "flagged_share_last_100_cancel_predictions": round(self.flagged_share.value, 4),
                "latency_ms": {"count": len(d.values), "p50": round(d.percentile(50), 3),
                               "p95": round(d.percentile(95), 3), "p99": round(d.percentile(99), 3)},
                "by_endpoint": dict(self.by_endpoint)}


METRICS = Metrics()


def log_prediction(model_version, endpoint, prediction, confidence, latency_ms):
    """Append one JSON line. Only these six fields (plus timestamp) are ever written."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "model_version": model_version, "endpoint": endpoint, "prediction": prediction,
            "confidence": None if confidence is None else round(float(confidence), 4),
            "latency_ms": round(float(latency_ms), 3)}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
