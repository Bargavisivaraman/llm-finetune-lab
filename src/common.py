"""Shared helpers: device selection, model loading, and label parsing."""
from __future__ import annotations

import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import LABELS


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_tokenizer(model_name: str):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(model_name: str, device: str):
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    model.to(device)
    return model


def parse_label(text: str) -> str:
    """Extract the predicted sentiment label from generated text.

    Returns the first label keyword found, else 'neutral' as a safe default.
    """
    t = text.lower()
    # look at the part after the last 'sentiment:' if present
    if "sentiment:" in t:
        t = t.split("sentiment:")[-1]
    for lab in LABELS:
        if re.search(rf"\b{lab}\b", t):
            return lab
    return "neutral"
