from functools import lru_cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app import config


@lru_cache
def _load():
    tok = AutoTokenizer.from_pretrained(config.NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(config.NLI_MODEL).eval()
    labels = {name.lower(): idx for idx, name in model.config.id2label.items()}
    # NLI models have an "entailment" label; MiniCheck is binary (1 = supported)
    support_idx = labels.get("entailment", labels.get("supported", 1))
    return tok, model, support_idx

def windows(text: str, size: int = 250, overlap: int = 50) -> list[str]:
    """Split long sources so each NLI input fits in 512 tokens."""
    words = text.split()
    if len(words) <= size:
        return [text] if words else []
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - overlap, step)]


@torch.inference_mode()
def support_score(claim: str, sources: list[str]) -> float:
    """Highest probability that any window of the cited sources entails the claim."""
    premises = [w for s in sources for w in windows(s)]
    if not premises:
        return 0.0
    tok, model, entail_idx = _load()
    batch = tok(premises, [claim] * len(premises), truncation="only_first",
                max_length=512, padding=True, return_tensors="pt")
    probs = model(**batch).logits.softmax(dim=-1)[:, entail_idx]
    return float(probs.max())


def check_claims(claims: list[dict], chunks: list[dict]) -> tuple[list[dict], list[dict]]:
    kept, removed = [], []
    for c in claims:
        sources = [chunks[i - 1]["content"] for i in c["citations"]]
        score = round(support_score(c["text"], sources), 3)
        (kept if score >= config.NLI_THRESHOLD else removed).append({**c, "support": score})
    return kept, removed