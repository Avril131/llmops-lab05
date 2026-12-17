"""FastAPI application for the LLM inference service."""

import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from .config import MAX_INPUT_LENGTH
from .metrics import get_metrics
from .service import generate_response

app = FastAPI(title="LLMOps Assignment 3")
logger = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    """Bound and normalize input before expensive inference work."""

    text: str = Field(min_length=1, max_length=MAX_INPUT_LENGTH)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):
        if not value.strip():
            raise ValueError("text must not be blank")
        return value.strip()


@app.get("/health")
def health():
    """Report API liveness without downloading or loading model weights."""
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        return generate_response(request.text)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Model inference failed")
        raise HTTPException(
            status_code=503, detail="Inference temporarily unavailable"
        ) from exc


@app.get("/metrics")
def metrics():
    return get_metrics()
