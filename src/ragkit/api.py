"""FastAPI application exposing the RAG pipeline over HTTP.

Endpoints:
    POST /ingest  — index a set of documents
    POST /query   — retrieve passages and generate an answer
    GET  /health  — liveness/readiness probe

The app holds a single in-process :class:`~ragkit.pipeline.RAGPipeline` and
pre-loads the bundled corpus at startup so ``/query`` works immediately. Call
``/ingest`` to replace the corpus with your own documents.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import Settings
from .corpus import CORPUS
from .pipeline import RAGPipeline
from .retriever import Document


class DocumentIn(BaseModel):
    """A document to ingest."""

    doc_id: str = Field(..., description="Unique document identifier.")
    text: str = Field(..., min_length=1, description="Document body.")


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(..., min_length=1)


class IngestResponse(BaseModel):
    num_documents: int
    num_chunks: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(None, ge=1, le=50)
    unique_documents: bool = Field(
        False, description="Return at most one passage from each source document."
    )


class PassageOut(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    score: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    passages: list[PassageOut]


class HealthResponse(BaseModel):
    status: str
    ingested: bool
    num_chunks: int


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build a FastAPI app around a fresh pipeline pre-loaded with the corpus."""
    settings = settings or Settings()
    app = FastAPI(
        title="Tanisa Semantic Search",
        version="0.1.0",
        description="An offline-first retrieval and question-answering toolkit.",
    )
    pipeline = RAGPipeline(settings)
    pipeline.ingest(list(CORPUS))

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            ingested=pipeline.ingested,
            num_chunks=pipeline.retriever.num_chunks,
        )

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(request: IngestRequest) -> IngestResponse:
        documents = [Document(d.doc_id, d.text) for d in request.documents]
        try:
            num_chunks = pipeline.ingest(documents)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return IngestResponse(num_documents=len(documents), num_chunks=num_chunks)

    @app.post("/query", response_model=QueryResponse)
    def query(request: QueryRequest) -> QueryResponse:
        if not pipeline.ingested:
            raise HTTPException(status_code=409, detail="no documents ingested yet")
        result = pipeline.query(
            request.question,
            top_k=request.top_k,
            unique_documents=request.unique_documents,
        )
        return QueryResponse(
            question=result.question,
            answer=result.answer,
            passages=[
                PassageOut(
                    chunk_id=p.chunk_id,
                    doc_id=p.doc_id,
                    text=p.text,
                    score=p.score,
                )
                for p in result.passages
            ],
        )

    return app


app = create_app()
