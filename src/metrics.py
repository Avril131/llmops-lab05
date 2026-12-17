"""Small thread-safe, per-process operational metrics."""

import math
from threading import Lock

_request_count = 0
_total_latency = 0.0
_lock = Lock()


def record_request():
    """Record one completed or attempted request."""
    global _request_count
    with _lock:
        _request_count += 1


def record_latency(seconds: float):
    """Record finite nonnegative request latency in seconds."""
    global _total_latency
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("latency must be finite and nonnegative")
    with _lock:
        _total_latency += seconds


def get_metrics():
    """Return request count and average latency, including cold-start time."""
    with _lock:
        return {
            "request_count": _request_count,
            "average_latency": round(_total_latency / _request_count, 6)
            if _request_count else 0.0,
        }
