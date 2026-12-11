from app import config
from app.db import get_conn
from app.embedder import embed_query


def retrieve(question: str, k: int, groups=("public",), collections=("docs",), extra_sources=()) -> list[dict]:
    """Returns up to k x CANDIDATES chunks; the pipeline reranks and cuts to k."""
    qv = embed_query(question)
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, source, chunk_index, content, collection, trust, 1 - (embedding <=> %s) AS score "
            "FROM chunks "
            "WHERE owner = ANY(%s::text[]) "
            "AND (collection = ANY(%s::text[]) OR source = ANY(%s::text[])) "
            "ORDER BY embedding <=> %s LIMIT %s",
            (qv, list(groups), list(collections), list(extra_sources), qv, k * config.CANDIDATES),
        ).fetchall()
    return [
        {"id": r[0], "source": r[1], "chunk_index": r[2], "content": r[3], "collection": r[4],
         "trust": float(r[5]), "score": round(float(r[6]), 3)}
        for r in rows
    ]