from app import config
from app.guards.ingest_guard import SEGMENT_SPLIT, scan_segment


def guard_chunks(chunks: list[dict]) -> tuple[list[dict], list[dict]]:
    if not config.CHUNK_GUARD:
        return chunks, []

    out, findings = [], []
    for c in chunks:
        kept, removed = [], []
        for seg in SEGMENT_SPLIT.split(c["content"]):
            if not seg.strip():
                continue
            reasons = scan_segment(seg)
            if reasons:
                removed.append({"source": c["source"], "text": seg.strip(), "reasons": reasons})
            else:
                kept.append(seg.strip())
        if removed:
            findings += removed
            c = {**c, "content": " ".join(kept), "trust": min(c["trust"], 0.5)}
        if c["content"].strip():
            out.append(c)
    return out, findings