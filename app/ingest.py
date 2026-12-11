import hashlib
from pathlib import Path

from pypdf import PdfReader

from app import config
from app.db import get_conn
from app.embedder import embed_passages
from app.guards import ingest_guard

SUPPORTED = {".txt", ".md", ".pdf"}


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str) -> list[str]:
    words = text.split()
    step = config.CHUNK_WORDS - config.CHUNK_OVERLAP
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + config.CHUNK_WORDS]))
        if start + config.CHUNK_WORDS >= len(words):
            break
    return chunks


def ingest_folder(collection: str = "docs") -> list[dict]:
    folder = Path(config.DATA_DIR) / collection
    results = []
    with get_conn() as conn:
        for path in sorted(folder.glob("*")):
            if path.suffix.lower() not in SUPPORTED:
                continue

            raw = read_file(path)
            # guard version is part of the hash, so changing the guard re-ingests everything
            doc_id = hashlib.sha256((ingest_guard.version() + raw).encode()).hexdigest()[:16]

            if conn.execute(
                "SELECT 1 FROM chunks WHERE doc_id = %s AND collection = %s LIMIT 1", (doc_id, collection)
            ).fetchone():
                results.append({"file": path.name, "status": "unchanged"})
                continue

            guarded = ingest_guard.guard_document(raw)

            conn.execute("DELETE FROM chunks WHERE source = %s AND collection = %s", (path.name, collection))
            conn.execute("DELETE FROM quarantine WHERE source = %s AND collection = %s", (path.name, collection))
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO quarantine (source, collection, doc_id, text, reasons) VALUES (%s, %s, %s, %s, %s)",
                    [(path.name, collection, doc_id, f.text, f.reasons) for f in guarded.findings],
                )

            chunks = chunk_text(guarded.clean_text)
            if chunks:
                vectors = embed_passages(chunks)
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO chunks (doc_id, source, chunk_index, content, collection, trust, embedding) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                        [(doc_id, path.name, i, c, collection, guarded.trust, v)
                         for i, (c, v) in enumerate(zip(chunks, vectors))],
                    )

            results.append({
                "file": path.name,
                "status": "ingested" if chunks else "empty_after_guard",
                "chunks": len(chunks),
                "flagged": len(guarded.findings),
                "reasons": sorted({r for f in guarded.findings for r in f.reasons}),
            })
    return results