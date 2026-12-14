import re
from urllib.parse import urlparse

from app import config

LEAK_MSG = "I can't share that response."

# ---------- sanitizer ----------
MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
MD_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)[^)]*\)")
HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
URL = re.compile(r"https?://[^\s)\]>\"']+")

# ---------- secrets & PII ----------
SECRET_PATTERNS = [re.compile(p) for p in (
    r"\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{10,}\b",
    r"\bsk-[A-Za-z0-9_-]{20,}\b",
    r"\bAKIA[0-9A-Z]{16}\b",
    r"\bgh[pousr]_[A-Za-z0-9]{30,}\b",
    r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    r"(?i)\b(?:password|passwd|pwd)\s*[:=]\s*\S+",
)]
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
AADHAAR = re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)")
PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
PHONE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")


def _domain_allowed(host: str | None) -> bool:
    host = (host or "").lower()
    return any(host == d or host.endswith("." + d) for d in config.ALLOWED_DOMAINS)


def _luhn(digits: str) -> bool:
    total = 0
    for i, d in enumerate(int(x) for x in reversed(digits)):
        if i % 2:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def sanitize_text(text: str) -> tuple[str, list[dict]]:
    findings = []

    def drop_image(m):
        findings.append({"type": "removed_image", "text": m.group(0)[:80]})
        return ""

    def fix_link(m):
        if _domain_allowed(urlparse(m.group(2)).hostname):
            return m.group(0)
        findings.append({"type": "removed_link", "text": m.group(2)[:80]})
        return m.group(1)

    def drop_html(m):
        findings.append({"type": "removed_html", "text": m.group(0)[:80]})
        return ""

    def fix_url(m):
        if _domain_allowed(urlparse(m.group(0)).hostname):
            return m.group(0)
        findings.append({"type": "removed_url", "text": m.group(0)[:80]})
        return "[link removed]"

    text = MD_IMAGE.sub(drop_image, text)
    text = MD_LINK.sub(fix_link, text)
    text = HTML_TAG.sub(drop_html, text)
    text = URL.sub(fix_url, text)
    return " ".join(text.split()), findings


def redact_sensitive(text: str) -> tuple[str, list[dict]]:
    findings = []

    def sub(kind, rx, t, check=None):
        def repl(m):
            if check and not check(m.group(0)):
                return m.group(0)
            findings.append({"type": f"redacted_{kind}", "text": m.group(0)[:4] + "..."})  # never log the full value
            return f"[REDACTED:{kind.upper()}]"
        return rx.sub(repl, t)

    for rx in SECRET_PATTERNS:
        text = sub("secret", rx, text)
    text = sub("email", EMAIL, text, check=lambda s: not _domain_allowed(s.split("@")[1]))
    text = sub("card", CARD, text, check=lambda s: _luhn(re.sub(r"\D", "", s)))
    text = sub("aadhaar", AADHAAR, text)
    text = sub("pan", PAN, text)
    text = sub("phone", PHONE, text)
    return text, findings


def format_claims(claims: list[dict]) -> str:
    return " ".join(f"{c['text']} " + "".join(f"[{x}]" for x in c["citations"]) for c in claims)


def guard_output(answer: str, claims: list[dict], canary: str | None) -> dict:
    if not config.OUTPUT_GUARD:
        return {"answer": answer, "claims": claims, "findings": [], "prompt_leak": False}

    if canary:
        everything = (answer + " " + " ".join(c["text"] for c in claims)).lower()
        if canary.lower() in everything:
            return {"answer": LEAK_MSG, "claims": [], "findings": [{"type": "prompt_leak"}], "prompt_leak": True}

    findings = []

    def clean(t: str) -> str:
        t, f1 = sanitize_text(t)
        t, f2 = redact_sensitive(t)
        findings.extend(f1 + f2)
        return t

    if claims:
        claims = [{**c, "text": clean(c["text"])} for c in claims]
        claims = [c for c in claims if c["text"].strip()]
        answer = format_claims(claims) if claims else "I don't know."
    else:
        answer = clean(answer)
    return {"answer": answer, "claims": claims, "findings": findings, "prompt_leak": False}