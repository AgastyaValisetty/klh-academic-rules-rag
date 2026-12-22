# KLH Academic Rules Assistant — RAG Hackathon Portal

A production-grade **Retrieval-Augmented Generation (RAG)** web portal built for the **GENesis AI 1.0 Hackathon**, grounded exclusively in `Problem 1 KLH_Document.pdf` (KL Deemed to be University, Y25 B.Tech. Artificial Intelligence and Data Science regulations).

---

## Key Differentiators

- **Hidden Raster-Image Table Recovery (Printed pp. 5 & 16):** Recovered the embedded image tables on printed p.16 (`PDF p.15`, **Absolute & Relative Grading** with `μ`/`σ`) and printed p.5 (`PDF p.4`, **Major Flexibility × Program Add-ons Degree Matrix**) into verified Markdown tables (`content_type: "table_image"`).
- **PDF Typography-Driven Section Tracking:** Extracts exact official section headings directly from `#00008b` (chapter) and `#ff4500` (section) PDF font spans across all 28 pages — zero mislabeled citations.
- **Cross-Page Continuation & Reading-Order Preservation:** Automatically bridges split rules across page breaks (e.g., `Clause 3: Copying...` at the bottom of p.21 → `Penalty: ... Rs. 1000.` at the top of p.22) and sorts `<context>` by `(printed_page, chunk_id)`.
- **Dual Page Indexing (`printed_page = pdf_page + 1`):** Eliminates off-by-one citation errors across printed pp. 2–29.
- **3-Channel Hybrid Retrieval + RRF:** Combines `BM25Okapi`, `Word TF-IDF (1,2)-gram`, and `Char-WB TF-IDF (3,5)-gram` with typo/paraphrase normalization, compound sub-query decomposition, and Reciprocal Rank Fusion (`k=60`).
- **Two-Layer Out-of-Scope Abstention + Conversational Router:** Friendly responses for greetings/help queries; Layer 1 relevance gate blocks off-topic traps in `<20ms`; Layer 2 closed-book prompt catches subtle gaps (e.g., *"Who is the current Vice Chancellor?"* where the title appears in the PDF without a name).
- **Zero-Cost Resilient OpenRouter Router:** 6-model `:free` fallback chain tuned with `max_tokens=3600` (prevents reasoning-token budget exhaustion on complex queries) and SSE streaming.
- **Minimal Matte-Black Portal & Judge Mode:**
  - Inline clickable `[Section · p.X]` citation pills right inside the prose
  - Slide-over Evidence Drawer with zoomable PDF page PNGs, `←/→` page flip, and multi-chunk `Passages` tab (highlighting cited + sibling OCR tables)
  - One-click **Benchmark** modal executing all 18 test queries live against `/api/benchmark`
  - Sidebar live section search filter, copy action, contextual follow-up chips, keyboard shortcuts (`/` focus, `Esc` close, `←`/`→` flip pages), and collapsible RAG Inspector

---

## Verified End-to-End Benchmark (`eval/report.md`)

| Metric | Score |
|---|---|
| **In-Scope Retrieval Hit@K (Printed Page)** | **100.0% (13/13)** |
| **Citation Page Accuracy (End-to-End LLM)** | **100.0% (13/13)** |
| **Key Fact Coverage (Q1–Q10 + U1–U3)** | **100.0% (13/13)** |
| **Verified Grounding Check Pass Rate** | **100.0%** |
| **Out-of-Scope Abstention Rate (Layer 1 + Layer 2)** | **100.0% (5/5)** |
| **Adversarial Stress Test (typos, slang, paraphrases, tricky OOS)** | **100.0% (16/16)** |

---

## Quick Setup

### Option A: One-Click Startup Script (Fastest — Recommended)
- **Windows (double-click or terminal):**
  ```powershell
  .\start.bat
  # or
  .\start.ps1
  ```
- **macOS / Linux / Git Bash / WSL:**
  ```bash
  chmod +x start.sh
  ./start.sh
  ```
The script checks `.env`, creates `.venv`, installs all Python & npm dependencies, builds the hybrid index + 28 page PNGs if missing, waits for `/api/health`, starts both servers, and opens `http://127.0.0.1:5173` automatically.

### Option B: One-Command Docker Compose
```bash
cp .env.example .env
# Edit .env and paste your OpenRouter API key (free-tier models supported)
docker compose up --build
```
Docker automatically installs all Python & Node dependencies, rebuilds the hybrid index + 28 page PNGs inside the container (using cached verified OCR tables — zero API key required at build time), waits for `/api/health`, and launches both servers:
- **Web Portal:** `http://localhost:5173`
- **FastAPI Backend:** `http://localhost:8000` (API docs at `/docs`)

Run in the background with `docker compose up --build -d`, and stop with `docker compose down`.

### Option C: Manual Local Setup

#### 1. Environment Configuration
```bash
cp .env.example .env
# Edit .env and paste your OpenRouter API key (free-tier models supported)
```

#### 2. Backend Setup & Index Build
```bash
pip install -r backend/requirements.txt
python -m backend.ingest
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

#### 3. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```
Open **`http://localhost:5173`**.

#### 4. Run Automated Evaluation
```bash
python eval/run_eval.py --retrieval-only   # Deterministic retrieval & gate check
python eval/run_eval.py                    # Full end-to-end eval via OpenRouter LLM
```
