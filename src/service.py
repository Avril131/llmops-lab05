"""Application service layer for inference requests."""

from time import perf_counter

from .config import MAX_INPUT_LENGTH, MODEL_NAME
from .metrics import record_latency, record_request
from .model import predict


def generate_response(text: str) -> dict:
    """Validate input, time inference attempts, and return a stable response."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = text.strip()
    if not text or len(text) > MAX_INPUT_LENGTH:
        raise ValueError(f"text must contain 1 to {MAX_INPUT_LENGTH} characters")
    start = perf_counter()
    record_request()
    try:
        return {"response": predict(text), "model": MODEL_NAME}
    finally:
        record_latency(perf_counter() - start)
