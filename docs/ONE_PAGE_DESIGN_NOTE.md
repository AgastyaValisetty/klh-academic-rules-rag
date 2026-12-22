# Design Note: KLH Academic Rules Assistant (RAG Architecture)

**Knowledge Source:** `Problem 1 KLH_Document.pdf` (28 PDF pages · Printed pp. 2–29 · ~90.4K chars · B.Tech. AI & DS Y25)  
**Stack:** Python (FastAPI, PyMuPDF, `rank-bm25`, `scikit-learn`) · OpenRouter Free-Tier LLM Router · React + Vite + Tailwind CSS

---

## 1. Document Audit & Multimodal Table Recovery

Auditing `KLH_Document.pdf` revealed **three critical failure modes** that break naive RAG pipelines:

1. **Hidden Raster-Image Tables (Printed pp. 5 & 16):** Both the **Absolute Grading** and **Relative Grading** tables on printed p.16 (`PDF p.15`, including `μ`/`σ` definitions) and the **Major Flexibility × Program Add-ons Degree Matrix** on printed p.5 (`PDF p.4`) are embedded raster images rather than selectable text. We recover them into verified Markdown tables cached in `data/extracted/vision_tables.json` (`content_type: "table_image"`).
2. **Printed Page Offset (`printed_page = pdf_page + 1`):** `PDF p.1` is printed as **p.2** and `PDF p.28` as **p.29**. Every chunk stores both `printed_page` (primary citation) and `pdf_page` (image rendering), eliminating off-by-one citation errors.
3. **Cross-Page Split Rules:** On printed **p.21 → p.22**, *Clause 3: Copying from unauthorized material* ends at the bottom of p.21 while its `Penalty: ... fine of Rs. 1000.` begins at the top of p.22. Neighbor expansion + reading-order sorting keep split clauses intact.

---

## 2. Typography-Driven Chunking Strategy

Using PyMuPDF font-span inspection, every official heading is color-coded in the PDF itself (`#00008b` chapters, `#ff4500` sections). `backend/ingest.py` splits strictly on these real headings to produce **118 accurately labeled chunks** (`96 text`, `3 table_native`, `3 table_image`, `16 faq`):

- **Atomic Tables & FAQs:** Native tables (pp. 2, 3, 13) and OCR tables (pp. 5, 16) are never split mid-row; FAQ pairs (pp. 28–29) remain intact `Q:/A:` units.
- **Clean Whole-Unit Overlap:** Prose chunks (`≤1,450 chars`) overlap along whole bullets/clauses rather than cutting mid-word.
- **Contextual Metadata Prefix:** At index time, each chunk includes `[Section | Subsection | Printed Page | Type]`.

---

## 3. Hybrid Retrieval, Intent Routing & Two-Layer Abstention

1. **Conversational Intent Router:** Handles greetings, help queries, thanks, and goodbyes naturally without triggering false refusal badges.
2. **Deterministic Query Normalization & Decomposition:** Normalizes student shorthand/typos (`attendnce`, `min`, `reqd`, `sem`), decomposes compound questions into sub-queries, and applies conservative domain synonym expansion (e.g., `chits` → `malpractice`, `someone else write` → `impersonation`).
3. **3-Channel Hybrid Retrieval + RRF:** Scores each sub-query across **BM25Okapi** (exact numbers/clauses), **Word TF-IDF (1,2)-gram** (key phrases), and **Char-WB TF-IDF (3,5)-gram** (fuzzy/acronym robustness), fused via **Reciprocal Rank Fusion** (`k=60`) with cross-page continuation neighbor expansion.
4. **Two-Layer Out-of-Scope Gate:** *Layer 1* rejects unsupported queries (hostel fees, bus timings, placements, dress code) in `<20ms` using tuned lexical/char/coverage thresholds. *Layer 2* closed-book prompting catches subtle gaps where a term appears without the requested fact (e.g., *"Who is the current Vice Chancellor?"*).

---

## 4. Grounding Prompt, Citation Verification & Benchmark

- **Reading-Order Context & Closed-Book Prompt:** Context chunks are sorted by `(printed_page, chunk_id)` so cross-page continuations remain adjacent. Answers must come strictly from `<context>` with inline `[Section Name · p.X]` citations.
- **Server-Side Verification & Interactive UI:** Regex (with strict `\b(?:p\.\s*|page\s+)` boundaries) verifies every cited page belongs to the retrieved chunks and powers inline clickable pills opening the exact PDF page PNG and all sibling chunks (including OCR tables).
- **Resilient Free-Tier Routing:** 6-model OpenRouter `:free` fallback chain with `max_tokens=3600` (preventing reasoning-token exhaustion on complex multi-clause queries) and SSE streaming.

**Verified Full End-to-End Evaluation (`eval/report.md`):** **100.0% (13/13)** Retrieval Hit@K · **100.0% (13/13)** Citation Accuracy · **100.0% (13/13)** Key Fact Coverage · **100.0% (5/5)** Out-of-Scope Abstention · **100.0% (16/16)** Adversarial Stress Test.
