"""Evaluate the base model vs the LoRA fine-tuned model on held-out data.

Reports accuracy and macro-F1 for both, plus a per-class breakdown, so you can
quantify exactly how much the fine-tune improved sentiment classification.

Example
-------
python -m src.evaluate --model sshleifer/tiny-gpt2 --adapter outputs/adapter --max-examples 40
"""
from __future__ import annotations

import argparse

import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score

from .common import load_base_model, load_tokenizer, parse_label, pick_device
from .data import LABELS, load_split


@torch.no_grad()
def predict(model, tok, prompts, device, batch_size=16) -> list[str]:
    preds = []
    model.eval()
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        out = model.generate(
            **enc, max_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id
        )
        for j in range(len(batch)):
            gen = tok.decode(out[j][enc["input_ids"].shape[1] :], skip_special_tokens=True)
            preds.append(parse_label(gen))
    return preds


def score(name: str, gold: list[str], pred: list[str]) -> dict:
    acc = accuracy_score(gold, pred)
    f1 = f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)
    print(f"\n=== {name} ===")
    print(f"accuracy: {acc:.3f}   macro-F1: {f1:.3f}")
    print(classification_report(gold, pred, labels=LABELS, zero_division=0))
    return {"accuracy": round(acc, 3), "macro_f1": round(f1, 3)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    p.add_argument("--adapter", default="outputs/adapter")
    p.add_argument("--max-examples", type=int, default=None)
    args = p.parse_args()

    device = pick_device()
    tok = load_tokenizer(args.model)
    tok.padding_side = "left"  # left-pad for batched generation

    _, test, source = load_split(max_examples=args.max_examples)
    prompts = [ex["prompt"] for ex in test]
    gold = [ex["label"] for ex in test]
    print(f"Device: {device} | source: {source} | test examples: {len(test)}")

    base = load_base_model(args.model, device)
    base_pred = predict(base, tok, prompts, device)
    base_metrics = score("BASE (no fine-tuning)", gold, base_pred)
    del base

    from peft import PeftModel

    ft = load_base_model(args.model, device)
    ft = PeftModel.from_pretrained(ft, args.adapter).to(device)
    ft_pred = predict(ft, tok, prompts, device)
    ft_metrics = score("FINE-TUNED (LoRA)", gold, ft_pred)

    d_acc = ft_metrics["accuracy"] - base_metrics["accuracy"]
    d_f1 = ft_metrics["macro_f1"] - base_metrics["macro_f1"]
    print("\n================ SUMMARY ================")
    print(f"accuracy: {base_metrics['accuracy']:.3f} -> {ft_metrics['accuracy']:.3f}  (delta {d_acc:+.3f})")
    print(f"macro-F1: {base_metrics['macro_f1']:.3f} -> {ft_metrics['macro_f1']:.3f}  (delta {d_f1:+.3f})")


if __name__ == "__main__":
    main()
