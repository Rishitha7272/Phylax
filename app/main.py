from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app import config
from app.db import init_db
from app.ingest import ingest_folder
from app.llm import answer
from app.retrieve import retrieve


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
def ingest():
    return {"results": ingest_folder()}


@app.post("/ask")
def ask(req: AskRequest):
    chunks = retrieve(req.question, req.top_k)
    if not chunks:
        return {"answer": "I don't know.", "sources": []}
    return {
        "answer": answer(req.question, chunks),
        "sources": [
            {"n": i, "source": c["source"], "chunk_index": c["chunk_index"], "score": c["score"]}
            for i, c in enumerate(chunks, 1)
        ],
    }