"""Interactive inference with the fine-tuned LoRA adapter.

Pass sentences as args, or run with no args to classify a few built-in examples.

Example
-------
python -m src.predict --model HuggingFaceTB/SmolLM-135M --adapter outputs/adapter \
    "Shares jumped after the company beat earnings" "The firm issued a profit warning"
"""
from __future__ import annotations

import argparse

import torch
from peft import PeftModel

from .common import load_base_model, load_tokenizer, parse_label, pick_device
from .data import format_example

DEMO = [
    "The company beat earnings estimates and raised full-year guidance.",
    "Shares plunged after the firm missed revenue expectations and cut its dividend.",
    "The board will announce the date of its annual meeting next week.",
]


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="HuggingFaceTB/SmolLM-135M")
    p.add_argument("--adapter", default="outputs/adapter")
    p.add_argument("sentences", nargs="*")
    args = p.parse_args()

    device = pick_device()
    tok = load_tokenizer(args.model)
    tok.padding_side = "left"
    model = load_base_model(args.model, device)
    model = PeftModel.from_pretrained(model, args.adapter).to(device)
    model.eval()

    sentences = args.sentences or DEMO
    for s in sentences:
        prompt = format_example(s)["prompt"]
        enc = tok(prompt, return_tensors="pt").to(device)
        out = model.generate(**enc, max_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id)
        gen = tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
        print(f"[{parse_label(gen):>8}]  {s}")


if __name__ == "__main__":
    main()
