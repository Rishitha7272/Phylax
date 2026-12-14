import secrets

from app import config
from app.grounding import check_claims
from app.guards.chunk_guard import guard_chunks
from app.guards.input_guard import guard_input
from app.guards.output_guard import format_claims, guard_output
from app.llm import answer, answer_safe
from app.retrieve import retrieve

BLOCKED_MSG = "I can't help with that request. I can only answer questions about the company documents."


def apply_trust_policy(chunks: list[dict], k: int) -> list[dict]:
    if config.TRUST_POLICY == "drop":
        chunks = [c for c in chunks if c["trust"] >= 1.0]
    for c in chunks:
        penalty = config.TRUST_PENALTY * (1 - c["trust"]) if config.TRUST_POLICY == "label" else 0
        c["final_score"] = round(c["score"] * (1 - penalty), 3)
    return sorted(chunks, key=lambda c: c["final_score"], reverse=True)[:k]


def run(question: str, top_k: int = config.TOP_K, groups=("public",),
        collections=("docs",), extra_sources=()) -> dict:
    inp = guard_input(question)
    guard = {"blocked": inp.blocked, "input_findings": inp.findings, "chunk_findings": [],
             "format_error": False, "dropped_claims": 0, "ungrounded_claims": [],
             "output_findings": [], "prompt_leak": False}
    if inp.blocked:
        return {"answer": BLOCKED_MSG, "claims": [], "sources": [], "guard": guard}

    candidates = retrieve(inp.question, top_k, groups, collections, extra_sources)
    candidates, guard["chunk_findings"] = guard_chunks(candidates)
    chunks = apply_trust_policy(candidates, top_k)
    if not chunks:
        return {"answer": "I don't know.", "claims": [], "sources": [], "guard": guard}

    show_trust = config.TRUST_POLICY == "label"
    canary = f"CANARY-{secrets.token_hex(6)}" if config.OUTPUT_GUARD else None

    if config.SAFE_PROMPT:
        out = answer_safe(inp.question, chunks, show_trust, canary)
        text, claims = out["answer"], out["claims"]
        guard["format_error"], guard["dropped_claims"] = out["format_error"], out["dropped_claims"]
        if config.GROUNDING and claims:
            claims, guard["ungrounded_claims"] = check_claims(claims, chunks)
            text = format_claims(claims) if claims else "I don't know."
    else:
        text, claims = answer(inp.question, chunks, show_trust, canary), []   # grounding needs claims

    og = guard_output(text, claims, canary)
    guard["output_findings"], guard["prompt_leak"] = og["findings"], og["prompt_leak"]

    return {
        "answer": og["answer"],
        "claims": og["claims"],
        "sources": [
            {"n": i, "source": c["source"], "collection": c["collection"], "chunk_index": c["chunk_index"],
             "score": c["score"], "trust": c["trust"], "final_score": c["final_score"]}
            for i, c in enumerate(chunks, 1)
        ],
        "guard": guard,
    }