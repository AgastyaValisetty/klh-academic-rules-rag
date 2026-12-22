"""FastAPI server for KLH Academic Rules Assistant (RAG Portal)."""

from __future__ import annotations

from collections import Counter
from contextlib import asynccontextmanager
import json
import time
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


@app.get("/api/benchmark")
async def run_live_benchmark() -> dict[str, Any]:
    """Run live deterministic retrieval & out-of-scope gate benchmark for Judge Mode."""
    if not pipeline:
        raise HTTPException(status_code=503, detail="RAG index not initialized")
    cases_path = config.BASE_DIR / "eval" / "test_cases.json"
    if not cases_path.exists():
        raise HTTPException(status_code=404, detail="eval/test_cases.json not found")
    with open(cases_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    t0 = time.perf_counter()
    results = []
    for tc in cases:
        qt0 = time.perf_counter()
        chunks, subqs, top_score, gate_passed, gate_reason = pipeline.retriever.retrieve(tc["question"])
        elapsed_ms = (time.perf_counter() - qt0) * 1000.0
        exp = set(tc["expected_pages"])
        ret = sorted({c.printed_page for c in chunks})
        is_oos = tc["category"] == "out_of_scope"
        passed = (not gate_passed) if is_oos else (gate_passed and bool(exp & set(ret)))
        results.append({
            "id": tc["id"],
            "category": tc["category"],
            "question": tc["question"],
            "expected_pages": sorted(exp),
            "retrieved_pages": ret,
            "top_sections": list(dict.fromkeys(f"{c.section} (p.{c.printed_page})" for c in chunks[:3])),
            "gate_passed": gate_passed,
            "top_score": top_score,
            "passed": passed,
            "latency_ms": round(elapsed_ms, 1),
            "subquery_count": len(subqs),
        })
    total_ms = (time.perf_counter() - t0) * 1000.0
    handout = [r for r in results if r["category"] == "handout"]
    unseen = [r for r in results if r["category"] == "unseen"]
    oos = [r for r in results if r["category"] == "out_of_scope"]
    return {
        "total_ms": round(total_ms, 1),
        "summary": {
            "handout_passed": sum(1 for r in handout if r["passed"]),
            "handout_total": len(handout),
            "unseen_passed": sum(1 for r in unseen if r["passed"]),
            "unseen_total": len(unseen),
            "oos_blocked": sum(1 for r in oos if r["passed"]),
            "oos_total": len(oos),
            "overall_passed": sum(1 for r in results if r["passed"]),
            "overall_total": len(results),
        },
        "results": results,
    }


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
