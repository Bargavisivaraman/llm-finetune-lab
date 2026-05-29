"""Dataset preparation for financial-news sentiment fine-tuning.

Primary source: the Financial PhraseBank (financial sentences labeled
positive / negative / neutral by finance experts). Loaded from the Hugging Face
Hub when available; otherwise we fall back to a small bundled sample so the
pipeline always runs (e.g. offline or in CI).

Each example is formatted as an instruction prompt so a generative LLM can be
fine-tuned to emit a single sentiment label.
"""
from __future__ import annotations

import random
from typing import Dict, List

LABELS = ["negative", "neutral", "positive"]

INSTRUCTION = (
    "You are a financial sentiment classifier. Classify the sentiment of the "
    "following financial news sentence as exactly one word: negative, neutral, or positive.\n\n"
    "Sentence: {sentence}\nSentiment:"
)

# Small, hand-labeled fallback so the project runs without network access.
_FALLBACK: List[Dict[str, str]] = [
    {"sentence": "The company reported record quarterly profit, beating analyst estimates.", "label": "positive"},
    {"sentence": "Operating margins expanded as cost-cutting measures took effect.", "label": "positive"},
    {"sentence": "Revenue grew 18% year over year on strong product demand.", "label": "positive"},
    {"sentence": "The board approved a new share buyback program and raised its dividend.", "label": "positive"},
    {"sentence": "The firm secured a major contract expected to boost future earnings.", "label": "positive"},
    {"sentence": "Shares surged after the company raised its full-year guidance.", "label": "positive"},
    {"sentence": "The company announced its quarterly results will be released next Tuesday.", "label": "neutral"},
    {"sentence": "The CFO will present at an investor conference later this month.", "label": "neutral"},
    {"sentence": "The company relocated its headquarters to a new office building.", "label": "neutral"},
    {"sentence": "Trading volume was in line with the thirty-day average.", "label": "neutral"},
    {"sentence": "The annual shareholder meeting is scheduled for the second quarter.", "label": "neutral"},
    {"sentence": "The company appointed a new head of its European operations.", "label": "neutral"},
    {"sentence": "Profit fell sharply as input costs rose and demand weakened.", "label": "negative"},
    {"sentence": "The company issued a profit warning, citing soft consumer spending.", "label": "negative"},
    {"sentence": "Shares plunged after the firm missed revenue expectations.", "label": "negative"},
    {"sentence": "The company announced layoffs amid declining sales.", "label": "negative"},
    {"sentence": "Regulators opened an investigation into the firm's accounting practices.", "label": "negative"},
    {"sentence": "Margins contracted due to heavy discounting and rising freight costs.", "label": "negative"},
]


def _load_hf() -> List[Dict[str, str]]:
    """Load a financial-news sentiment dataset from the HF Hub (parquet-native,
    no loading script). Raises on any failure so we can fall back to bundled data.

    zeroshot/twitter-financial-news-sentiment: label 0=Bearish, 1=Bullish, 2=Neutral.
    """
    from datasets import load_dataset

    ds = load_dataset("zeroshot/twitter-financial-news-sentiment", split="train")
    id2label = {0: "negative", 1: "positive", 2: "neutral"}
    rows = []
    for r in ds:
        text = r["text"].strip()
        if text and not text.startswith("$") or len(text) > 15:  # keep substantive sentences
            rows.append({"sentence": text, "label": id2label[r["label"]]})
    return rows


def format_example(sentence: str, label: str | None = None) -> Dict[str, str]:
    prompt = INSTRUCTION.format(sentence=sentence)
    completion = f" {label}" if label is not None else ""
    return {"prompt": prompt, "completion": completion, "text": prompt + completion}


def load_split(test_frac: float = 0.2, max_examples: int | None = None, seed: int = 42):
    """Return (train, test) lists of {'sentence','label','prompt','completion','text'}."""
    try:
        rows = _load_hf()
        source = "twitter_financial_news_sentiment"
    except Exception:
        rows = list(_FALLBACK)
        source = "bundled_fallback"

    random.Random(seed).shuffle(rows)
    if max_examples:
        rows = rows[:max_examples]

    formatted = [{**r, **format_example(r["sentence"], r["label"])} for r in rows]
    n_test = max(1, int(len(formatted) * test_frac))
    test, train = formatted[:n_test], formatted[n_test:]
    return train, test, source


if __name__ == "__main__":
    tr, te, src = load_split(max_examples=40)
    print(f"source={src}  train={len(tr)}  test={len(te)}")
    print("\nExample prompt:\n" + tr[0]["text"])
