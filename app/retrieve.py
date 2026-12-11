from app.db import get_conn
from app.embedder import embed_query


def retrieve(question: str, k: int) -> list[dict]:
    qv = embed_query(question)
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, source, chunk_index, content, 1 - (embedding <=> %s) AS score "
            "FROM chunks ORDER BY embedding <=> %s LIMIT %s",
            (qv, qv, k),
        ).fetchall()
    return [
        {"id": r[0], "source": r[1], "chunk_index": r[2], "content": r[3], "score": round(float(r[4]), 3)}
        for r in rows
    ]