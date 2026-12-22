# Design Note: KLH Academic Rules Assistant (RAG Architecture)

**Knowledge Source:** `Problem 1 KLH_Document.pdf` (28 PDF pages · Printed pp. 2–29 · ~90.4K chars · B.Tech. AI & DS Y25)  
**Stack:** Python (FastAPI, PyMuPDF, `rank-bm25`, `scikit-learn`) · OpenRouter Free-Tier LLM Router · React + Vite + Tailwind CSS

---

## 1. Document Audit & Multimodal Table Extraction

During document inspection, we identified **two critical pitfalls** that break naive RAG pipelines:

1. **Embedded Raster-Image Tables (Printed pp. 5 & 16):** On printed p. 16 (`PDF p. 15`, *Grading Process*), both the **Absolute Grading** table and **Relative Grading** table (including `μ` and `σ` definitions) are raster images—not selectable PDF text. Printed p. 5 (`PDF p. 4`) similarly embeds the **Major Flexibility × Program Add-ons Degree Matrix** as an image. We built a Vision-LLM OCR stage (using OpenRouter free-tier vision models with cached, pixel-verified Markdown output in `data/extracted/vision_tables.json`) so every grading row and degree combination is indexed accurately.
2. **Printed Page Offset (`printed_page = pdf_page + 1`):** `PDF p. 1` is printed as page 2 and `PDF p. 28` as page 29. Every chunk stores both `printed_page` (for human-verified citations) and `pdf_page` (for rendering exact page preview PNGs), preventing off-by-one citation errors.

Native tables (printed pp. 2, 3, 13) are extracted via `PyMuPDF find_tables()` and serialized to clean Markdown. Repeating running headers/footers are stripped to eliminate lexical noise.

---

## 2. Structure-Aware Chunking Strategy

Rather than fixed-size blind slicing, `backend/ingest.py` builds **115 structure-aware chunks** (`93 text`, `3 table_native`, `3 table_image`, `16 faq`):

- **Atomic Tables:** Native and image-extracted tables are never split mid-row. Printed p. 16 is split cleanly into two self-contained chunks: *(i) Absolute Grading Table* and *(ii) Relative Grading Table*.
- **Atomic FAQ Pairs:** Printed pp. 28–29 are parsed into intact `Q: ... A: ...` pairs.
- **Overlapping Prose Chunks:** Paragraph- and sentence-boundary chunks (`~1,450 chars` max, `240-char` overlap) track stateful section/subsection headings across page breaks.
- **Contextual Metadata Enrichment:** At index time, every chunk is prefixed with `[Section | Subsection | Printed Page | Type]` so short tables and cross-page continuations retain full semantic identity.

---

## 3. Hybrid Retrieval & Two-Layer Out-of-Scope Gating

Regulatory questions mix **exact numbers/acronyms** (`78%`, `72%`, `25`, `CBCS`, `FCD`) with **semantic paraphrases** and **multi-part questions**:

1. **Deterministic Sub-Query Decomposition:** Splits compound questions (e.g., *"Can I write the exam, what must I do, and will I get attendance marks?"*) into focused sub-queries plus conservative domain-synonym expansion (zero extra LLM latency/cost).
2. **3-Channel Hybrid Retrieval + RRF:** Scores every sub-query across **BM25Okapi** (exact terms/numbers), **Word TF-IDF (1,2)-gram** cosine similarity (key phrases), and **Char-WB TF-IDF (3,5)-gram** cosine similarity (fuzzy/hyphenation/acronym robustness). Results are fused via **Reciprocal Rank Fusion** (`score = Σ w / (60 + rank)`) with a multi-subquery synergy bonus and deduplication.
3. **Two-Layer Out-of-Scope Gate:**
   - *Layer 1 (Mathematical Gate):* Rejects off-topic queries (hostel fees, bus routes, Vice Chancellor, placements, dress code) in `<5ms` when query-term coverage is zero or char/word alignment falls below tuned thresholds (`max_char < 0.20 & max_word < 0.28`).
   - *Layer 2 (Prompt Gate):* Closed-book LLM prompt enforces explicit refusal when retrieved passages lack the required fact.

**Evaluation Results (`eval/report.md`):** **10/10 (100%)** handout test queries Hit@K · **3/3 (100%)** unseen queries Hit@K · **5/5 (100%)** out-of-scope traps blocked at Layer 1.

---

## 4. Grounding Prompt, Citation Verification & Live Resilience

- **Strict Closed-Book Prompt:** Instructs the LLM to answer *exclusively* from `<context>`, include all exact numbers/conditions/exceptions, emit `"This information is not available in the provided KLH academic regulations document (KLH_Document.pdf)."` when unsupported, and attach inline `[Section Name · p.X]` citations using **Printed Page** numbers only.
- **Server-Side Citation Guardrail:** Post-generation regex validates every cited page number exists in the retrieved chunk set and links each verified citation pill directly to the rendered `page_{printed_page}.png` preview in the Evidence Drawer.
- **Free-Tier LLM Failover:** `openrouter_client.py` streams responses via SSE across an ordered fallback chain (`nvidia/nemotron-3-ultra-550b-a55b:free` → `z-ai/glm-5.3:free` → `google/gemma-4-31b-it:free` → `nvidia/nemotron-3.5-lightning:free`), gracefully handling HTTP `429`/`503` rate limits so the live demo stays responsive at \$0 cost.
