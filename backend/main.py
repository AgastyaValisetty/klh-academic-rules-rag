"""FastAPI server for KLH Academic Rules Assistant (RAG Portal)."""

from __future__ import annotations

from collections import Counter
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .rag_pipeline import RAGPipeline
from .schemas import ChatRequest, ChatResponse, DocumentStats


pipeline: RAGPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    pipeline = RAGPipeline()
    yield


app = FastAPI(
    title="KLH Academic Rules Assistant API",
    version="1.0.0",
    description="Production-grade grounded RAG backend for Problem 1 KLH_Document.pdf",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if config.FRONTEND_PAGES_DIR.exists():
    app.mount("/pages", StaticFiles(directory=str(config.FRONTEND_PAGES_DIR)), name="pages")


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "index_loaded": pipeline is not None,
        "chunk_count": len(pipeline.retriever.chunks) if pipeline else 0,
        "api_key_configured": bool(config.OPENROUTER_API_KEY),
        "primary_model": config.LLM_MODELS[0] if config.LLM_MODELS else None,
    }


@app.get("/api/document/stats", response_model=DocumentStats)
async def document_stats() -> DocumentStats:
    if not pipeline:
        raise HTTPException(status_code=503, detail="RAG index not initialized")
    chunks = pipeline.retriever.chunks
    by_type = dict(Counter(c["content_type"] for c in chunks))
    sec_pages: dict[str, set[int]] = {}
    for c in chunks:
        sec_pages.setdefault(c["section"], set()).add(c["printed_page"])
    sections = [
        {"section": sec, "pages": sorted(pages), "chunk_count": sum(1 for c in chunks if c["section"] == sec)}
        for sec, pages in sorted(sec_pages.items(), key=lambda kv: min(kv[1]))
    ]
    all_printed = sorted({c["printed_page"] for c in chunks})
    return DocumentStats(
        document_name=config.PDF_PATH.name,
        total_pdf_pages=len(all_printed),
        printed_page_range=f"{all_printed[0]}–{all_printed[-1]}" if all_printed else "N/A",
        page_offset="printed_page = pdf_page + 1",
        total_chunks=len(chunks),
        chunks_by_type=by_type,
        sections=sections,
        models_configured=config.LLM_MODELS,
        vision_models_configured=config.VISION_MODELS,
    )


@app.get("/api/chunks")
async def list_chunks(page: int | None = None, content_type: str | None = None) -> dict[str, Any]:
    if not pipeline:
        raise HTTPException(status_code=503, detail="RAG index not initialized")
    items = pipeline.retriever.chunks
    if page is not None:
        items = [c for c in items if c["printed_page"] == page]
    if content_type:
        items = [c for c in items if c["content_type"] == content_type]
    return {"count": len(items), "chunks": items}


@app.get("/api/chunks/{chunk_id}")
async def get_chunk(chunk_id: str) -> dict[str, Any]:
    if not pipeline:
        raise HTTPException(status_code=503, detail="RAG index not initialized")
    for c in pipeline.retriever.chunks:
        if c["chunk_id"] == chunk_id:
            return c
    raise HTTPException(status_code=404, detail=f"Chunk {chunk_id} not found")


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    if not pipeline:
        raise HTTPException(status_code=503, detail="RAG index not initialized")
    try:
        return await pipeline.answer(
            question=req.question,
            history=req.history,
            top_k=req.top_k,
            include_debug=req.include_debug,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    if not pipeline:
        raise HTTPException(status_code=503, detail="RAG index not initialized")
    return StreamingResponse(
        pipeline.stream_answer(
            question=req.question,
            history=req.history,
            top_k=req.top_k,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
