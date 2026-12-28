"""
FastAPI service for the PDF RAG assistant.

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs   (interactive Swagger UI, auto-generated)
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import rag


class AskRequest(BaseModel):
    question: str = Field(..., examples=["How long is the return window?"])
    k: int = Field(3, ge=1, le=10, description="How many chunks to retrieve")


class Source(BaseModel):
    document: str
    page: int


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Index the PDFs in data/ once on startup (no-op if already indexed).
    rag.index_documents()
    yield


app = FastAPI(
    title="PDF RAG Assistant",
    description="Ask questions about your PDFs. Answers are grounded in the "
                "documents and return page-level citations. Runs fully local on Ollama.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": rag.count()}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """Answer a question using only the indexed documents, with citations."""
    return rag.ask(req.question, req.k)


@app.post("/reindex")
def reindex():
    """Rebuild the index from the PDFs currently in data/ (use after adding files)."""
    return rag.index_documents(force=True)
