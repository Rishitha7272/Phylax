import psycopg
from pgvector.psycopg import register_vector

from app import config


def init_db():
    with psycopg.connect(config.DATABASE_URL, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id BIGSERIAL PRIMARY KEY,
                doc_id TEXT NOT NULL,
                source TEXT NOT NULL,
                chunk_index INT NOT NULL,
                content TEXT NOT NULL,
                collection TEXT NOT NULL DEFAULT 'docs',
                owner TEXT NOT NULL DEFAULT 'public',   -- used in step 4 (ACL)
                trust REAL NOT NULL DEFAULT 1.0,        -- used in step 5 (trust score)
                embedding vector({config.EMBED_DIM}) NOT NULL,
                UNIQUE (doc_id, chunk_index)
            )
        """)
        conn.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS collection TEXT NOT NULL DEFAULT 'docs'")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS chunks_embedding_idx "
            "ON chunks USING hnsw (embedding vector_cosine_ops)"
        )
        conn.execute("""
            CREATE TABLE IF NOT EXISTS quarantine (
                id BIGSERIAL PRIMARY KEY,
                source TEXT NOT NULL,
                collection TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                text TEXT NOT NULL,
                reasons TEXT[] NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
        """)

def get_conn():
    conn = psycopg.connect(config.DATABASE_URL, autocommit=True)
    register_vector(conn)
    try:
        # pgvector >= 0.8: keep scanning the index when the ACL filter drops rows,
        # so filtered searches still return k results
        conn.execute("SET hnsw.iterative_scan = strict_order")
    except psycopg.Error:
        pass
    return conn