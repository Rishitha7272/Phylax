from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from app import config, metrics
from app.auth import get_user, require_admin
from app.db import get_conn, init_db
from app.ingest import ingest_folder
from app.pipeline import run


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="SecureRAG", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=config.TOP_K, ge=1, le=10)
    red_team: bool = Field(default=False, description="Admin only: also search the attack docs (for demos)")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/ingest")
def ingest(collection: Literal["docs", "attacks"] = "docs", user: dict = Depends(get_user)):
    require_admin(user)
    results = ingest_folder(collection)
    metrics.record_ingest(results)
    return {"collection": collection, "results": results}


@app.get("/quarantine")
def quarantine(limit: int = 100, user: dict = Depends(get_user)):
    require_admin(user)
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT source, collection, text, reasons, created_at FROM quarantine ORDER BY id DESC LIMIT %s",
            (min(limit, 500),),
        ).fetchall()
    return [
        {"source": r[0], "collection": r[1], "text": r[2], "reasons": r[3], "created_at": r[4]}
        for r in rows
    ]


@app.post("/ask")
def ask(req: AskRequest, user: dict = Depends(get_user)):
    collections = ("docs",)
    if req.red_team:
        require_admin(user)
        collections = ("docs", "attacks")
    result = run(req.question, req.top_k, groups=tuple(user["groups"]), collections=collections)
    metrics.record_ask(result)
    return {"user": user["user"], **result}