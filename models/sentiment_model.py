"""FinBERT headline scorer (TRD 11.4, D68): live display only, never a model input (D9).

It sits in `models/` because `transformers` loads `torch`, and model libraries are imported
only here (rule 4). The checkpoint is `FINBERT_MODEL` at the pinned `FINBERT_REVISION`, read
from the local Hugging Face cache (downloaded once, about 440 MB). A headline's score is
P(positive) minus P(negative), from -1 to +1.
"""
from __future__ import annotations

from typing import Callable, Sequence

import config

_PIPELINES: dict[tuple[str, str], Callable] = {}


def model_version() -> str:
    return f"{config.FINBERT_MODEL}@{config.FINBERT_REVISION[:7]}"


def _pipeline(model: str, revision: str):
    key = (model, revision)
    if key not in _PIPELINES:
        from transformers import pipeline           # loads torch; CPU is enough for headlines
        _PIPELINES[key] = pipeline("text-classification", model=model, revision=revision,
                                   top_k=None, device=-1)
    return _PIPELINES[key]


def finbert_scorer(*, model: str | None = None,
                   revision: str | None = None) -> Callable[[Sequence[str]], list[float]]:
    """A function from headlines to scores. The checkpoint loads on the first call."""
    model, revision = model or config.FINBERT_MODEL, revision or config.FINBERT_REVISION

    def score(texts: Sequence[str]) -> list[float]:
        texts = list(texts)
        if not texts:
            return []
        out = []
        for labels in _pipeline(model, revision)(texts, truncation=True):
            p = {d["label"].lower(): float(d["score"]) for d in labels}
            out.append(round(p.get("positive", 0.0) - p.get("negative", 0.0), 4))
        return out

    return score
