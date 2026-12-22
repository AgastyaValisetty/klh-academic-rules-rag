"""Multimodal ingestion & hybrid index builder for Problem 1 KLH_Document.pdf.

Key engineering features:
1. Dual page tracking: printed_page (= pdf_page + 1) and pdf_page.
2. Header/footer stripping to avoid index noise.
3. Native table extraction (PyMuPDF find_tables) -> clean Markdown.
4. Embedded raster-image table detection (printed pp. 5 & 16) -> free-tier Vision LLM OCR -> cached Markdown.
5. Structure-aware parent-child chunking:
   - Atomic tables (never split mid-row)
   - Atomic FAQ Q&A pairs
   - Sentence/paragraph-aware prose chunks with overlap
6. Pre-rendered page PNGs for the web portal's side-by-side Evidence Drawer.
7. Hybrid index persistence: BM25Okapi + Word TF-IDF + Char-WB TF-IDF (zero external embedding API dependency).
"""

from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path
from typing import Any

import pymupdf
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config
from .openrouter_client import extract_table_from_image_sync


# Known top-level headings in KLH_Document.pdf (for clean section tracking)
HEADER_PATTERNS = [
    r"^Y25:\s*B\.Tech\.\s*-\s*Artificial Intelligence and Data Science\s*$",
    r"^Koneru Lakshmaiah Education Foundation\s*\(Deemed to be University\)\s*$",
]

KNOWN_SECTION_HEADINGS = [
    "Program Educational Objectives (PEOs)",
    "Program Outcomes & Program Specific Outcomes (PO & PSO)",
    "Program Rules & Regulations",
    "Admission Eligibility Criteria",
    "Program Structure",
    "Major Flexibility",
    "Program Add-ons",
    "Registration Process",
    "Special Purpose Semesters",
    "Academic Flexibility",
    "Credit Load",
    "Add/Drop Policy",
    "Branch Change",
    "Change of Branch",
    "Attendance Policy",
    "Attendance",
    "Sports Representation",
    "Evaluation Process",
    "Semester-In Evaluation",
    "Semester-End Evaluation",
    "Absence in Assessment and Examination",
    "Grading Process",
    "Promotion Policy",
    "Award of Class",
    "Classification of Degrees",
    "Betterment",
    "Supplementary",
    "Academic Counselling",
    "Mentor-Mentee allocation",
    "Malpractice",
    "Disciplinary Action",
    "Examination Malpractice",
    "Course Handout",
    "Course Categories",
    "Engineering Sciences",
    "Professional Core",
    "Management elective",
    "Re-Registration",
    "Detention",
    "FAQs",
    "Internships",
    "Credit Transfer",
    "Honors",
    "Minor",
    "Double Major",
]


def _is_noise_line(line: str, printed_page: int) -> bool:
    s = line.strip()
    if not s:
        return False
    if s == str(printed_page):
        return True
    for pat in HEADER_PATTERNS:
        if re.match(pat, s, re.IGNORECASE):
            return True
    return False


def _detect_printed_page(raw_text: str, pdf_page: int) -> int:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    for ln in lines[:4]:
        if ln.isdigit():
            val = int(ln)
            if 1 <= val <= 100:
                return val
    return pdf_page + 1


def _strip_headers_footers(raw_text: str, printed_page: int) -> str:
    cleaned: list[str] = []
    for ln in raw_text.splitlines():
        if _is_noise_line(ln, printed_page):
            continue
        cleaned.append(ln.rstrip())
    text = "\n".join(cleaned)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _table_to_markdown(rows: list[list[Any]]) -> str:
    if not rows:
        return ""
    norm_rows: list[list[str]] = []
    for r in rows:
        cells = []
        for c in r:
            val = "" if c is None else str(c).replace("\n", " ").strip()
            val = re.sub(r"\s+", " ", val)
            val = val.replace("|", "\\|")
            cells.append(val)
        if any(cells):
            norm_rows.append(cells)
    if not norm_rows:
        return ""
    width = max(len(r) for r in norm_rows)
    norm_rows = [r + [""] * (width - len(r)) for r in norm_rows]
    header = "| " + " | ".join(norm_rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm_rows[1:]]
    return "\n".join([header, sep] + body)


def _extract_native_tables(page: pymupdf.Page) -> list[dict[str, Any]]:
    tables_out: list[dict[str, Any]] = []
    try:
        found = page.find_tables()
    except Exception:
        return tables_out
    for idx, tab in enumerate(found.tables):
        try:
            rows = tab.extract()
            md = _table_to_markdown(rows)
            if md and len(rows) >= 2:
                tables_out.append({
                    "table_index": idx,
                    "bbox": list(tab.bbox),
                    "markdown": md,
                })
        except Exception:
            continue
    return tables_out


def _extract_vision_tables(doc: pymupdf.Document, force: bool = False) -> dict[str, list[dict[str, str]]]:
    """Use free-tier Vision LLM to transcribe embedded raster-image tables (p.5, p.16)."""
    if config.VISION_TABLES_PATH.exists() and not force:
        with open(config.VISION_TABLES_PATH, "r", encoding="utf-8") as f:
            cached = json.load(f)
        print(f"Loaded cached vision tables from {config.VISION_TABLES_PATH} (pages: {list(cached.keys())})")
        return cached

    results: dict[str, list[dict[str, str]]] = {}
    prompt = (
        "You are transcribing an academic university regulations PDF page that contains embedded table image(s).\n"
        "Extract EVERY table image on this page into exact, clean GitHub-flavored Markdown tables.\n"
        "Preserve ALL headers, row labels, numbers, ranges, inequality symbols (>=, <=, <, >), Greek letters (μ, σ), "
        "and footnotes/captions beneath the tables verbatim.\n"
        "Do NOT summarize, omit any row, or invent anything. Output ONLY the Markdown tables and their exact captions/footnotes."
    )

    for i, page in enumerate(doc):
        imgs = page.get_images(full=True)
        if not imgs:
            continue
        pdf_page = i + 1
        printed_page = _detect_printed_page(page.get_text("text"), pdf_page)
        print(f"Running Vision-LLM table OCR on PDF p.{pdf_page} (printed p.{printed_page}, {len(imgs)} image(s))...")
        pix = page.get_pixmap(dpi=200)
        img_bytes = pix.tobytes("png")
        try:
            md_text, model_used = extract_table_from_image_sync(img_bytes, prompt)
            results[str(printed_page)] = [
                {
                    "printed_page": printed_page,
                    "pdf_page": pdf_page,
                    "model_used": model_used,
                    "markdown": md_text.strip(),
                }
            ]
            print(f"  -> OK via {model_used} ({len(md_text)} chars)")
        except Exception as exc:
            print(f"  -> WARN: Vision OCR failed for printed p.{printed_page}: {exc}")

    config.EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.VISION_TABLES_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return results


def _render_page_pngs(doc: pymupdf.Document, dpi: int = 120) -> None:
    """Render all 28 PDF pages to frontend/public/pages/page_{printed_page}.png."""
    config.FRONTEND_PAGES_DIR.mkdir(parents=True, exist_ok=True)
    for i, page in enumerate(doc):
        pdf_page = i + 1
        printed_page = _detect_printed_page(page.get_text("text"), pdf_page)
        out = config.FRONTEND_PAGES_DIR / f"page_{printed_page}.png"
        if not out.exists():
            pix = page.get_pixmap(dpi=dpi)
            pix.save(str(out))
    print(f"Rendered {len(doc)} page preview PNGs to {config.FRONTEND_PAGES_DIR}")


def _detect_heading_in_line(line: str) -> str | None:
    s = line.strip()
    if not s or len(s) > 95:
        return None
    # Strip trailing colon for matching
    s_clean = s.rstrip(":").strip()
    for known in KNOWN_SECTION_HEADINGS:
        if s_clean.lower() == known.lower() or s_clean.lower().startswith(known.lower() + " ("):
            return s_clean
    # Short title-like heading ending with colon (excluding FAQ answers / bullets)
    if (
        s.endswith(":")
        and len(s_clean) <= 55
        and len(s_clean.split()) <= 7
        and not s_clean.startswith(("Q:", "A:", "•", "-", "(", "Note"))
        and s_clean[0].isupper()
        and not s_clean.lower().startswith(("if ", "for ", "in ", "the ", "note"))
    ):
        return s_clean
    return None


def _split_into_overlapping_chunks(text: str, max_chars: int = 1400, overlap_chars: int = 240) -> list[str]:
    """Split prose cleanly along paragraph/sentence boundaries with overlap."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    # Split into paragraphs first
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for p in paragraphs:
        if len(p) <= max_chars:
            units.append(p)
        else:
            # Break long paragraph by lines / sentences
            lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
            for ln in lines:
                if len(ln) <= max_chars:
                    units.append(ln)
                else:
                    sents = re.split(r"(?<=[.!?])\s+", ln)
                    units.extend([s.strip() for s in sents if s.strip()])

    chunks: list[str] = []
    current = ""
    for u in units:
        if not current:
            current = u
        elif len(current) + 1 + len(u) <= max_chars:
            current = current + "\n" + u
        else:
            chunks.append(current.strip())
            # Keep tail overlap
            tail = current[-overlap_chars:] if len(current) > overlap_chars else current
            space_idx = tail.find(" ")
            if space_idx != -1 and space_idx < len(tail) // 2:
                tail = tail[space_idx + 1 :]
            current = (tail + "\n" + u).strip()
    if current:
        chunks.append(current.strip())
    return chunks


def _extract_faq_pairs(text: str) -> list[str]:
    """Extract atomic Q: ... A: ... pairs from FAQ pages."""
    # Normalize Q: markers
    parts = re.split(r"(?=\bQ\s*:\s*)", text)
    pairs: list[str] = []
    for p in parts:
        p = p.strip()
        if re.match(r"^Q\s*:", p) and re.search(r"\bA\s*:", p):
            pairs.append(re.sub(r"\s+\n", "\n", p).strip())
    return pairs


def _tokenize_bm25(text: str) -> list[str]:
    """BM25 tokenizer preserving numbers, percentages, acronyms, and grade symbols."""
    text = text.lower()
    # Preserve things like 75%, 10+2, a+, b+, r-19, y25, cgpa, sgpa
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?%?\+?|\+[a-z0-9]+", text)
    stopwords = {
        "the", "is", "are", "was", "were", "a", "an", "of", "to", "in", "for",
        "on", "at", "by", "with", "from", "as", "and", "or", "that", "this",
        "it", "be", "been", "being", "have", "has", "had", "do", "does", "did",
        "will", "would", "shall", "should", "may", "might", "can", "could",
    }
    return [t for t in tokens if t not in stopwords and len(t) > 1 or t in {"o", "a", "b", "c", "p", "f"}]


def _build_chunks_from_pages(
    pages_data: list[dict[str, Any]],
    vision_tables: dict[str, list[dict[str, str]]],
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    current_section = "General Information"
    current_subsection: str | None = None

    for p in pages_data:
        printed_page = p["printed_page"]
        pdf_page = p["pdf_page"]
        clean_text = p["text"]
        native_tables = p["native_tables"]
        page_key = str(printed_page)
        parent_id = f"p{printed_page}_parent"

        # 1. Handle FAQ pages atomically (printed pages 28-29)
        if "FAQs" in clean_text or (printed_page >= 28 and re.search(r"\bQ\s*:", clean_text)):
            current_section = "FAQs"
            current_subsection = None
            faq_pairs = _extract_faq_pairs(clean_text)
            if faq_pairs:
                for idx, pair in enumerate(faq_pairs):
                    cid = f"p{printed_page}_faq_{idx+1:02d}"
                    q_line = pair.splitlines()[0].replace("Q:", "").strip()[:70]
                    chunks.append({
                        "chunk_id": cid,
                        "section": "FAQs",
                        "subsection": q_line,
                        "printed_page": printed_page,
                        "pdf_page": pdf_page,
                        "content_type": "faq",
                        "parent_id": parent_id,
                        "text": pair,
                        "char_count": len(pair),
                        "token_estimate": max(1, len(pair) // 4),
                    })
                continue

        # 2. Extract structured prose segments by heading changes
        segments: list[tuple[str, str | None, str]] = []
        buf: list[str] = []
        for ln in clean_text.splitlines():
            detected = _detect_heading_in_line(ln)
            if detected and detected not in {"Course Handout"}:
                if buf:
                    seg_txt = "\n".join(buf).strip()
                    if len(seg_txt) >= 30:
                        segments.append((current_section, current_subsection, seg_txt))
                    buf = []
                # Decide whether major section or subsection
                if any(detected.lower() == k.lower() for k in KNOWN_SECTION_HEADINGS):
                    current_section = detected
                    current_subsection = None
                else:
                    current_subsection = detected
                buf.append(ln)
            else:
                buf.append(ln)
        if buf:
            seg_txt = "\n".join(buf).strip()
            if len(seg_txt) >= 20:
                segments.append((current_section, current_subsection, seg_txt))

        # 3. Emit prose chunks (structure-aware + overlapping)
        prose_idx = 0
        for sec, sub, seg_txt in segments:
            # Skip raw table text duplication on pages where we have clean native/vision tables
            sub_chunks = _split_into_overlapping_chunks(seg_txt, max_chars=1450, overlap_chars=240)
            for sc in sub_chunks:
                prose_idx += 1
                cid = f"p{printed_page}_txt_{prose_idx:02d}"
                chunks.append({
                    "chunk_id": cid,
                    "section": sec,
                    "subsection": sub,
                    "printed_page": printed_page,
                    "pdf_page": pdf_page,
                    "content_type": "text",
                    "parent_id": parent_id,
                    "text": sc,
                    "char_count": len(sc),
                    "token_estimate": max(1, len(sc) // 4),
                })

        # 4. Emit atomic native table chunks
        for t_idx, tab in enumerate(native_tables):
            md = tab["markdown"].strip()
            if not md:
                continue
            cid = f"p{printed_page}_tab_native_{t_idx+1:02d}"
            label = f"{current_section} — Table {t_idx+1}"
            chunks.append({
                "chunk_id": cid,
                "section": current_section,
                "subsection": label,
                "printed_page": printed_page,
                "pdf_page": pdf_page,
                "content_type": "table_native",
                "parent_id": parent_id,
                "text": md,
                "char_count": len(md),
                "token_estimate": max(1, len(md) // 4),
            })

        # 5. Emit atomic Vision-LLM OCR table chunks (p.5, p.16)
        if page_key in vision_tables:
            for v_idx, vtab in enumerate(vision_tables[page_key]):
                md = vtab.get("markdown", "").strip()
                if not md:
                    continue
                # If printed p.16 has both (i) Absolute and (ii) Relative grading, split cleanly into separate chunks!
                if "(ii) Relative Grading" in md or "Relative Grading" in md:
                    split_parts = re.split(r"(?=(?:###?\s*)?(?:\*\*|\()?i?i?\)?\s*Relative Grading)", md, maxsplit=1)
                    if len(split_parts) == 2 and len(split_parts[0].strip()) > 60 and len(split_parts[1].strip()) > 60:
                        abs_txt = split_parts[0].strip()
                        rel_txt = split_parts[1].strip()
                        chunks.append({
                            "chunk_id": f"p{printed_page}_tab_img_abs",
                            "section": "Grading Process",
                            "subsection": "(i) Absolute Grading Table",
                            "printed_page": printed_page,
                            "pdf_page": pdf_page,
                            "content_type": "table_image",
                            "parent_id": parent_id,
                            "text": abs_txt,
                            "char_count": len(abs_txt),
                            "token_estimate": max(1, len(abs_txt) // 4),
                        })
                        chunks.append({
                            "chunk_id": f"p{printed_page}_tab_img_rel",
                            "section": "Grading Process",
                            "subsection": "(ii) Relative Grading Table",
                            "printed_page": printed_page,
                            "pdf_page": pdf_page,
                            "content_type": "table_image",
                            "parent_id": parent_id,
                            "text": rel_txt,
                            "char_count": len(rel_txt),
                            "token_estimate": max(1, len(rel_txt) // 4),
                        })
                        continue

                cid = f"p{printed_page}_tab_img_{v_idx+1:02d}"
                sub_lbl = (
                    "Major Flexibility & Program Add-ons Degree Matrix"
                    if printed_page == 5
                    else f"{current_section} — Embedded Table"
                )
                chunks.append({
                    "chunk_id": cid,
                    "section": current_section,
                    "subsection": sub_lbl,
                    "printed_page": printed_page,
                    "pdf_page": pdf_page,
                    "content_type": "table_image",
                    "parent_id": parent_id,
                    "text": md,
                    "char_count": len(md),
                    "token_estimate": max(1, len(md) // 4),
                })

    return chunks


def _build_and_save_index(chunks: list[dict[str, Any]]) -> None:
    """Build hybrid BM25 + Word TF-IDF + Char-WB TF-IDF index and persist to disk."""
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # Contextual enrichment for indexing
    enriched_docs = []
    for c in chunks:
        sub = f" > {c['subsection']}" if c.get("subsection") else ""
        header = f"Section: {c['section']}{sub} | Page {c['printed_page']} | Type: {c['content_type']}"
        enriched_docs.append(f"{header}\n{c['text']}")

    bm25_corpus = [_tokenize_bm25(d) for d in enriched_docs]
    bm25 = BM25Okapi(bm25_corpus, k1=1.5, b=0.75)

    word_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=1,
        max_features=20000,
        token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\+\-\.%]*\b",
    )
    word_matrix = word_vectorizer.fit_transform(enriched_docs)

    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        min_df=1,
        max_features=25000,
    )
    char_matrix = char_vectorizer.fit_transform(enriched_docs)

    index_payload = {
        "chunks": chunks,
        "bm25": bm25,
        "word_vectorizer": word_vectorizer,
        "word_matrix": word_matrix,
        "char_vectorizer": char_vectorizer,
        "char_matrix": char_matrix,
    }
    out_path = config.INDEX_DIR / "hybrid_index.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(index_payload, f)
    print(f"Saved hybrid index ({len(chunks)} chunks) to {out_path}")


def run_ingestion(force_vision: bool = False) -> None:
    if not config.PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {config.PDF_PATH}")

    doc = pymupdf.open(str(config.PDF_PATH))
    print(f"Opened {config.PDF_PATH.name} ({len(doc)} PDF pages)")

    # Step 1: Pre-render page preview PNGs for the web portal
    _render_page_pngs(doc, dpi=120)

    # Step 2: Run / load Vision-LLM OCR for embedded raster-image tables (p.5, p.16)
    vision_tables = _extract_vision_tables(doc, force=force_vision)

    # Step 3: Extract clean text & native tables per page
    pages_data: list[dict[str, Any]] = []
    for i, page in enumerate(doc):
        pdf_page = i + 1
        raw_text = page.get_text("text")
        printed_page = _detect_printed_page(raw_text, pdf_page)
        clean_text = _strip_headers_footers(raw_text, printed_page)
        native_tables = _extract_native_tables(page)
        pages_data.append({
            "pdf_page": pdf_page,
            "printed_page": printed_page,
            "text": clean_text,
            "native_tables": native_tables,
            "image_count": len(page.get_images(full=True)),
        })

    config.EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.PAGES_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(pages_data, f, indent=2, ensure_ascii=False)

    # Step 4: Structure-aware chunking
    chunks = _build_chunks_from_pages(pages_data, vision_tables)
    with open(config.CHUNKS_PATH, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    type_counts: dict[str, int] = {}
    for c in chunks:
        t = c["content_type"]
        type_counts[t] = type_counts.get(t, 0) + 1
    print(f"Created {len(chunks)} chunks: {type_counts}")

    # Step 5: Build & persist hybrid BM25 + Word/Char TF-IDF index
    _build_and_save_index(chunks)


if __name__ == "__main__":
    force = "--force-vision" in sys.argv
    run_ingestion(force_vision=force)
