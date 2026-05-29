# LoRA Fine-Tuning for Financial News Sentiment

Parameter-efficient fine-tuning (LoRA) of a small open LLM to classify the sentiment
of financial news as **negative / neutral / positive**. The project shows the full loop:
dataset prep, LoRA training, a rigorous **before vs after** evaluation, and an inference demo.

## Headline result

Fine-tuning **SmolLM-135M** with LoRA (only **3.5% of parameters trained**, ~2.5 min on an
Apple-Silicon GPU) took the model from near-random to **80% accuracy** on a held-out test set:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Base SmolLM-135M (no fine-tuning) | 16.3% | 0.116 |
| **+ LoRA fine-tune** | **80.0%** | **0.718** |
| **Improvement** | **+63.7 pts** | **+0.602** |

> Numbers from `python -m src.evaluate` on 320 held-out examples
> (`zeroshot/twitter-financial-news-sentiment`). The base model mostly guesses one class;
> the fine-tuned adapter learns the task while leaving the base weights frozen.

## Why LoRA

Instead of updating all 135M weights, LoRA freezes the base model and trains small low-rank
adapter matrices injected into the linear layers (here, **4.88M trainable params**). Benefits:

- Trains in minutes on a free GPU (or even MPS / CPU for small models).
- The saved adapter is only a few MB, not a full model checkpoint.
- The same code scales straight up to larger models (e.g. `TinyLlama-1.1B`, `Llama-3.2-1B`)
  by changing one flag.

## Quickstart

```bash
python3.13 -m venv .venv && source .venv/bin/activate     # torch supports <=3.13
pip install -r requirements.txt

# Train (Apple Silicon / CPU friendly with the small model)
python -m src.train     --model HuggingFaceTB/SmolLM-135M --max-examples 1600 --epochs 3

# Evaluate base vs fine-tuned
python -m src.evaluate  --model HuggingFaceTB/SmolLM-135M --adapter outputs/adapter --max-examples 1600

# Try it on your own sentences
python -m src.predict "Shares jumped after the company beat earnings"
```

**Scale up on a free Colab GPU:** open `notebooks/finetune_colab.ipynb`, or just swap the model:

```bash
python -m src.train --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --epochs 3
```

**Runs anywhere:** if the Hub dataset is unavailable, the loader falls back to a small bundled
sample so the whole pipeline still runs offline.

## How it works

1. **`src/data.py`** — loads a financial-news sentiment dataset (parquet-native, no loading
   script) and formats each row into an instruction prompt:
   `"Classify the sentiment ... Sentence: <x>\nSentiment:"` with the label as the completion.
2. **`src/train.py`** — wraps the base model with a PEFT `LoraConfig` (`target_modules="all-linear"`,
   so it's architecture-agnostic), masks the prompt tokens so the loss is computed only on the
   label, and trains with the HF `Trainer`. Saves the adapter.
3. **`src/evaluate.py`** — generates predictions with the **base** and the **fine-tuned** model on
   the held-out split and reports accuracy, macro-F1, and a per-class breakdown.
4. **`src/predict.py`** — loads the adapter for quick inference on arbitrary sentences.

## Project layout

```
src/
  data.py       dataset loading + instruction formatting (+ offline fallback)
  common.py     device/model loading + robust label parsing
  train.py      LoRA fine-tuning (PEFT + HF Trainer)
  evaluate.py   base vs fine-tuned: accuracy / macro-F1 / per-class report
  predict.py    inference demo
notebooks/
  finetune_colab.ipynb   one-click train+eval on a free Colab GPU
```

## Tech

Python · PyTorch · Hugging Face Transformers · PEFT (LoRA) · Datasets · scikit-learn

> Educational project demonstrating parameter-efficient fine-tuning and evaluation.
