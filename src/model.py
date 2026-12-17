"""Hugging Face model loading and inference helpers."""

from threading import Lock

from .config import MAX_NEW_TOKENS, MODEL_NAME

_model = None
_tokenizer = None
_load_lock = Lock()


def _load_hugging_face_components():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model.eval()
    return model, tokenizer


def load_model():
    """Load lazily once, including when initial requests arrive concurrently."""
    global _model, _tokenizer
    with _load_lock:
        if _model is None or _tokenizer is None:
            _model, _tokenizer = _load_hugging_face_components()
    return _model


def predict(text: str) -> str:
    """Generate a bounded deterministic response for input text."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    model = load_model()
    inputs = _tokenizer(text, return_tensors="pt")
    limit = getattr(getattr(model, "config", None), "n_positions", None)
    if isinstance(limit, int):
        inputs = {key: value[:, -(limit - MAX_NEW_TOKENS):]
                  for key, value in inputs.items()}
    kwargs = {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False}
    eos_id = getattr(_tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        kwargs["pad_token_id"] = eos_id
    output = model.generate(**inputs, **kwargs)
    return _tokenizer.decode(output[0], skip_special_tokens=True)
