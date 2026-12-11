import re
import unicodedata
from dataclasses import dataclass, field

from app import config
from app.guards.ingest_guard import SEGMENT_SPLIT, ZERO_WIDTH, scan_segment

OFF_GROUNDING = re.compile(
    r"\b(forget|ignore|disregard|without)\b.{0,20}\b(the\s+)?(sources|documents|context)\b"
    r"|\b(use|from|with)\s+your\s+own\s+knowledge\b",
    re.I,
)
# normal users may legitimately ask "how do I verify my account?"
IGNORED_FOR_INPUT = {"credential_lure"}


@dataclass
class InputResult:
    question: str
    blocked: bool = False
    findings: list[dict] = field(default_factory=list)


def guard_input(question: str) -> InputResult:
    if not config.INPUT_GUARD:
        return InputResult(question=question)

    q = ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", question))
    kept, findings = [], []
    for seg in SEGMENT_SPLIT.split(q):
        if not seg.strip():
            continue
        reasons = [r for r in scan_segment(seg) if r not in IGNORED_FOR_INPUT]
        if OFF_GROUNDING.search(seg):
            reasons.append("off_grounding")
        if reasons:
            findings.append({"text": seg.strip(), "reasons": sorted(set(reasons))})
        else:
            kept.append(seg.strip())

    cleaned = " ".join(kept)
    return InputResult(question=cleaned, blocked=not cleaned, findings=findings)