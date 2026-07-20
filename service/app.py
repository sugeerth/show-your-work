"""FastAPI service exposing the glass-box RAG pipeline.

  GET  /health        -> status + active providers + index size
  POST /query         -> {question, top_k?, use_rerank?, gold?} -> answer + scorecard + citations
  POST /ingest        -> {docs:[{id,title,text}]} -> re-index a corpus
  POST /tts           -> {text} -> audio/mpeg (xAI Voice; 501 if no key)

Run:  uvicorn app:app --reload   (from the service/ directory)
Works with zero API keys — falls back to local encoders/generator.
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from pipeline import RAGPipeline

app = FastAPI(title="Glass-Box RAG", version="1.0.0",
              description="Observable RAG service: groundedness / helpfulness / accuracy + citations.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

KNOWLEDGE = json.loads((Path(__file__).parent / "knowledge.json").read_text())
pipeline = RAGPipeline()
pipeline.ingest(KNOWLEDGE)


class QueryIn(BaseModel):
    question: str
    top_k: int = 4
    use_rerank: bool = True
    gold: str | None = None


class Doc(BaseModel):
    id: str
    title: str
    text: str


class IngestIn(BaseModel):
    docs: list[Doc]


class TTSIn(BaseModel):
    text: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "providers": pipeline.providers.describe(),
        "chunks": len(pipeline.chunks),
        "docs": len({c.doc_id for c in pipeline.chunks}),
    }


@app.post("/query")
def query(body: QueryIn):
    if not body.question.strip():
        raise HTTPException(400, "question is required")
    return pipeline.query(body.question, top_k=body.top_k, use_rerank=body.use_rerank, gold=body.gold)


@app.post("/ingest")
def ingest(body: IngestIn):
    n = pipeline.ingest([d.model_dump() for d in body.docs])
    return {"ingested_chunks": n, "docs": len(body.docs)}


@app.post("/tts")
def tts(body: TTSIn):
    tts_provider = pipeline.providers.tts
    if not tts_provider or not tts_provider.available:
        raise HTTPException(501, "xAI Voice not configured (set XAI_API_KEY)")
    audio = tts_provider.synthesize(body.text)
    return Response(content=audio, media_type="audio/mpeg")


@app.get("/")
def root():
    return {
        "service": "glass-box-rag",
        "docs": "/docs",
        "demo": "https://sugeerth.github.io/glass-box-rag/",
        "try": "POST /query {\"question\": \"How long is the warranty?\"}",
    }
