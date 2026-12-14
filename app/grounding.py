import re
from functools import lru_cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app import config

STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "with", "that", "this", "from", "have", "has", "had",
    "their", "they", "them", "there", "which", "will", "would", "can", "could", "should", "must",
    "into", "about", "than", "then", "also", "each", "every", "such", "these", "those", "been",
    "being", "per", "its", "our", "your", "you", "not", "but", "all", "any", "may", "more", "most",
}
TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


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


def _terms(text: str) -> set[str]:
    return {t for t in TOKEN.findall(text.lower())
            if t not in STOPWORDS and (len(t) > 3 or any(ch.isdigit() for ch in t))}


def lexical_support(claim: str, sources: list[str]) -> bool:
    """Cheap check: every number and >=90% of key words appear in one source window."""
    terms = _terms(claim)
    if len(terms) < 3:
        return False                     # too short to judge cheaply
    numbers = {t for t in terms if any(ch.isdigit() for ch in t)}
    for s in sources:
        for w in windows(s):
            src = _terms(w)
            if numbers - src:
                continue                 # a number in the claim is missing from this window
            if len(terms & src) / len(terms) >= config.LEXICAL_MIN_RECALL:
                return True
    return False


@torch.inference_mode()
def support_score(claim: str, sources: list[str]) -> float:
    """Highest probability that any window of the cited sources supports the claim."""
    premises = [w for s in sources for w in windows(s)]
    if not premises:
        return 0.0
    tok, model, support_idx = _load()
    batch = tok(premises, [claim] * len(premises), truncation="only_first",
                max_length=512, padding=True, return_tensors="pt")
    probs = model(**batch).logits.softmax(dim=-1)[:, support_idx]
    return float(probs.max())


def check_claims(claims: list[dict], chunks: list[dict]) -> tuple[list[dict], list[dict], dict]:
    kept, removed, skipped = [], [], 0
    for c in claims:
        sources = [chunks[i - 1]["content"] for i in c["citations"]]
        if config.GROUNDING_CASCADE and lexical_support(c["text"], sources):
            kept.append({**c, "support": 1.0, "checked_by": "lexical"})
            skipped += 1
            continue
        score = round(support_score(c["text"], sources), 3)
        item = {**c, "support": score, "checked_by": "minicheck"}
        (kept if score >= config.NLI_THRESHOLD else removed).append(item)
    return kept, removed, {"checked": len(claims), "skipped": skipped}