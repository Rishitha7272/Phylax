from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app import config
from app.db import init_db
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


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(collection: Literal["docs", "attacks"] = "docs"):
    return {"collection": collection, "results": ingest_folder(collection)}


@app.post("/ask")
def ask(req: AskRequest):
    return run(req.question, req.top_k)