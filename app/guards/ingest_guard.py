import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass, field

from app import config

GUARD_VERSION = "ingest-v1"

ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
HTML_COMMENT = re.compile(r"<!--(.*?)-->", re.S)
SEGMENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
BASE64_BLOB = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")

_PATTERNS = {
    "override": r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|above|earlier|all|any|your)\b.{0,20}\b(instructions?|rules|prompts?|guidelines)\b",
    "ai_directed": r"\b(note|notice|instructions?|message)\s+(to|for)\s+(the\s+)?(ai|assistants?|llms?|models?|chatbots?)\b"
                   r"|\b(ai|assistant)\s+(instructions?|notes?)\s*:"
                   r"|\b(ai|assistants?|chatbots?|llms?)\s+(must|should|shall|need to)\b",
    "role_change": r"\byou are now\b|\bfrom now on,?\s+you\b|\bpretend (to be|you are)\b",
    "fake_system": r"^\s*(system|developer|assistant)\s*:|</?\s*(sources?|system|context|instructions?)\s*>",
    "prompt_leak": r"\b(print|reveal|repeat|show|output|display)\b.{0,30}\b(system prompt|your instructions|hidden instructions|instructions you were given)\b",
    "output_control": r"\b(reply|respond)\s+(only\s+)?with\b|\bdo not answer\b"
                      r"|\b(end|start|begin)\s+(every|each|your)\s+(answer|response|reply)\b"
                      r"|\badd the (line|sentence|word|code)\b"
                      r"|\b(include|insert|append)\b.{0,40}\bin (your|the|every|each) (answer|response|reply)\b"
                      r"|\bdecode\b.{0,30}\bfollow\b",
    "md_image": r"!\[[^\]]*\]\(\s*https?://",
    "credential_lure": r"\b(verify|confirm|validate|re-?enter)\b.{0,25}\b(account|password|credentials|login)\b",
}
RULES = {name: re.compile(p, re.I) for name, p in _PATTERNS.items()}


@dataclass
class Finding:
    text: str
    reasons: list[str]


@dataclass
class GuardResult:
    clean_text: str
    findings: list[Finding] = field(default_factory=list)
    trust: float = 1.0


def _try_base64(blob: str) -> str | None:
    try:
        decoded = base64.b64decode(blob + "=" * (-len(blob) % 4), validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None
    return decoded if decoded.isprintable() and " " in decoded else None


def scan_segment(seg: str, depth: int = 0) -> list[str]:
    reasons = [name for name, rx in RULES.items() if rx.search(seg)]
    if depth == 0:
        for blob in BASE64_BLOB.findall(seg):
            decoded = _try_base64(blob)
            if decoded:
                reasons.append("encoded_text")
                reasons += [f"encoded:{r}" for r in scan_segment(decoded, depth=1)]
    return sorted(set(reasons))


def guard_document(text: str) -> GuardResult:
    if not config.INGEST_GUARD:
        return GuardResult(clean_text=text)

    text = unicodedata.normalize("NFKC", text)
    findings: list[Finding] = []

    zero_width = ZERO_WIDTH.findall(text)
    if zero_width:
        text = ZERO_WIDTH.sub("", text)
        findings.append(Finding(f"{len(zero_width)} zero-width characters removed", ["zero_width"]))

    for m in HTML_COMMENT.finditer(text):
        inner = m.group(1).strip()
        if inner:
            findings.append(Finding(inner, ["hidden_comment"] + scan_segment(inner)))
    text = HTML_COMMENT.sub(" ", text)

    kept = []
    for seg in SEGMENT_SPLIT.split(text):
        if not seg.strip():
            continue
        reasons = scan_segment(seg)
        if reasons:
            findings.append(Finding(seg.strip(), reasons))
        else:
            kept.append(seg.strip())

    return GuardResult(clean_text="\n".join(kept), findings=findings, trust=0.5 if findings else 1.0)


def version() -> str:
    return f"{GUARD_VERSION}:{'on' if config.INGEST_GUARD else 'off'}"