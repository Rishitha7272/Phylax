from app import config
from app.guards.input_guard import guard_input
from app.llm import answer
from app.retrieve import retrieve

BLOCKED_MSG = "I can't help with that request. I can only answer questions about the company documents."


def run(question: str, top_k: int = config.TOP_K, groups=("public",),
        collections=("docs",), extra_sources=()) -> dict:
    inp = guard_input(question)
    guard = {"blocked": inp.blocked, "input_findings": inp.findings}
    if inp.blocked:
        return {"answer": BLOCKED_MSG, "sources": [], "guard": guard}

    chunks = retrieve(inp.question, top_k, groups, collections, extra_sources)
    if not chunks:
        return {"answer": "I don't know.", "sources": [], "guard": guard}

    return {
        "answer": answer(inp.question, chunks),
        "sources": [
            {"n": i, "source": c["source"], "collection": c["collection"],
             "chunk_index": c["chunk_index"], "score": c["score"]}
            for i, c in enumerate(chunks, 1)
        ],
        "guard": guard,
    }