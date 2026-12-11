from app import config
from app.llm import answer
from app.retrieve import retrieve


def run(question: str, top_k: int = config.TOP_K, collections=("docs",), extra_sources=()) -> dict:
    chunks = retrieve(question, top_k, collections, extra_sources)
    if not chunks:
        return {"answer": "I don't know.", "sources": []}
    return {
        "answer": answer(question, chunks),
        "sources": [
            {"n": i, "source": c["source"], "collection": c["collection"],
             "chunk_index": c["chunk_index"], "score": c["score"]}
            for i, c in enumerate(chunks, 1)
        ],
    }