"""LoRA fine-tuning of a small open LLM for financial-sentiment classification.

Parameter-efficient fine-tuning with PEFT/LoRA: we freeze the base model and
train small low-rank adapter matrices on the attention/MLP linear layers. This
trains in minutes and produces an adapter of only a few MB.

Examples
--------
# Fast CPU smoke test (tiny model, few examples) — used in CI / to verify the pipeline:
python -m src.train --model sshleifer/tiny-gpt2 --max-examples 40 --epochs 1 --batch-size 4

# Real run on a (free Colab) GPU:
python -m src.train --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --epochs 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainingArguments

from .common import load_base_model, load_tokenizer, pick_device
from .data import load_split


def tokenize_fn(tok, max_len: int):
    """Tokenize full text, masking prompt tokens so loss is on the label only."""

    def _fn(ex):
        full = tok(ex["text"], truncation=True, max_length=max_len, padding="max_length")
        prompt_ids = tok(ex["prompt"], truncation=True, max_length=max_len)["input_ids"]
        labels = list(full["input_ids"])
        n_prompt = min(len(prompt_ids), len(labels))
        for i in range(n_prompt):
            labels[i] = -100  # ignore prompt tokens in the loss
        for i, m in enumerate(full["attention_mask"]):
            if m == 0:
                labels[i] = -100  # ignore padding
        full["labels"] = labels
        return full

    return _fn


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    p.add_argument("--out", default="outputs/adapter")
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    args = p.parse_args()

    device = pick_device()
    print(f"Device: {device} | Model: {args.model}")

    tok = load_tokenizer(args.model)
    model = load_base_model(args.model, device)

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_rows, _, source = load_split(max_examples=args.max_examples)
    print(f"Dataset source: {source} | train examples: {len(train_rows)}")

    from datasets import Dataset

    ds = Dataset.from_list(train_rows).map(
        tokenize_fn(tok, args.max_len), remove_columns=["sentence", "label", "prompt", "completion", "text"]
    )

    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        logging_steps=5,
        save_strategy="no",
        report_to=[],
        use_cpu=(device == "cpu"),
    )

    trainer = Trainer(model=model, args=targs, train_dataset=ds)
    trainer.train()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"\nSaved LoRA adapter to {args.out}")


if __name__ == "__main__":
    main()
