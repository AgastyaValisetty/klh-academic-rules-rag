# KLH Academic Rules Assistant — RAG Hackathon Portal

A production-grade **Retrieval-Augmented Generation (RAG)** web portal built for the **GENesis AI 1.0 Hackathon**, grounded exclusively in `Problem 1 KLH_Document.pdf` (KL Deemed to be University, Y25 B.Tech. Artificial Intelligence and Data Science regulations).

---

## Key Differentiators

- **Hidden Raster-Image Table Recovery (Printed pp. 5 & 16):** Discovered that both the **Absolute Grading** and **Relative Grading** tables on printed p.16 (`PDF p.15`) and the **Program Add-ons Degree Matrix** on printed p.5 (`PDF p.4`) are embedded raster images rather than selectable text. Recovered into exact Markdown tables with `content_type: "table_image"`.
- **Dual Page Indexing (`printed_page = pdf_page + 1`):** Eliminates off-by-one citation errors across all 28 pages (`PDF p.1` = printed `p.2`, …, `PDF p.28` = printed `p.29`).
- **3-Channel Hybrid Retrieval + RRF:** Combines `BM25Okapi`, `Word TF-IDF (1,2)-gram`, and `Char-WB TF-IDF (3,5)-gram` cosine similarity with deterministic compound sub-query decomposition and Reciprocal Rank Fusion (`k=60`).
- **Zero-Cost Bulletproof OpenRouter Router:** Uses free-tier OpenRouter models with automatic failover & streaming SSE.
- **Two-Layer Out-of-Scope Abstention:** Layer 1 mathematical relevance gate blocks non-document queries in `<5ms` at zero LLM cost; Layer 2 closed-book system prompt enforces strict abstention and verifiable citations.
- **Live Citation Evidence Drawer:** Clicking any `[Section · p.X]` citation pill opens the exact extracted passage AND the **real rendered PDF page PNG** side-by-side with zoom controls.
- **Transparent RAG Inspector:** Expandable debug view showing decomposed sub-queries, per-channel scores (`BM25`, `Word`, `Char`, `Final`), active model, failovers, citation verification status, and latency.

---

## Benchmark Summary (`eval/report.md`)

| Metric | Score |
|---|---|
| **10 Official Handout Test Queries — Retrieval Hit@K (Printed Page)** | **10 / 10 (100.0%)** |
| **3 Unseen In-Scope Queries — Retrieval Hit@K (Printed Page)** | **3 / 3 (100.0%)** |
| **5 Out-of-Scope Trap Queries — Layer 1 Gate Block Rate** | **5 / 5 (100.0%)** |

---

## Quick Setup (One Command Each)

### 1. Environment Configuration
```bash
cp .env.example .env
# Edit .env and paste your OpenRouter API key (free-tier models supported)
```

### 2. Backend Setup & Index Build
```bash
pip install -r backend/requirements.txt
python -m backend.ingest          # Builds data/chunks.jsonl, hybrid_index.pkl & 28 page PNGs
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```
Open **`http://localhost:5173`** in your browser.

### 4. Run Automated Evaluation Harness
```bash
python eval/run_eval.py --retrieval-only   # Fast deterministic retrieval & gate benchmark
python eval/run_eval.py                    # Full end-to-end eval via OpenRouter LLM
```

---

## Repository Structure

- `backend/ingest.py` — Multimodal PDF ingestion, header/footer stripping, native + raster-image table handling, structure-aware chunking, hybrid index builder, page PNG rendering.
- `backend/retriever.py` — Compound sub-query decomposition, 3-channel hybrid retrieval (`BM25` + `Word TF-IDF` + `Char-WB TF-IDF`), RRF fusion, Layer 1 out-of-scope relevance gate.
- `backend/openrouter_client.py` — Free-tier OpenRouter client with automatic failover and SSE streaming.
- `backend/rag_pipeline.py` — Closed-book grounding prompt, citation extraction & server-side verification, SSE event streaming.
- `backend/main.py` — FastAPI REST/SSE server (`/api/chat`, `/api/chat/stream`, `/api/chunks`, `/api/document/stats`, `/pages/*`).
- `frontend/` — React + Vite + Tailwind web portal with Evidence Drawer and RAG Inspector.
- `eval/` — Test cases (`test_cases.json`), automated evaluator (`run_eval.py`), and generated report (`report.md`).
- `docs/ONE_PAGE_DESIGN_NOTE.md` — One-page architecture note for judges.
