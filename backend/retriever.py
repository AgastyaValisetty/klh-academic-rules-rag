"""Hybrid multi-channel retriever with compound sub-query decomposition, RRF fusion, and out-of-scope gating."""

from __future__ import annotations

import pickle
import re
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from . import config
from .ingest import _tokenize_bm25
from .schemas import RetrievedChunk


# Conservative domain-specific synonym & student-paraphrase expansions for academic regulations
SYNONYM_MAP: list[tuple[str, str]] = [
    (r"\bcopying\b|\bcheat(?:ing)?\b|\bchits?\b|\bslips?\b|\bunauthori[sz]ed material\b|\bimpersonation\b|\bproxy\b|\bsomeone else\s+(?:to\s+)?write\b|\bwrite my exam\b", "malpractice examination penalty clause"),
    (r"\bchange\s+(?:my\s+)?branch\b|\bbranch\s+change\b|\bslide\b", "branch transfer eligibility semester cgpa"),
    (r"\bmedical\b|\bsick\b|\bhospital\b|\bemergency\b", "medical condonation attendance certificate"),
    (r"\bfirst class with distinction\b|\bfcd\b|\bdistinction\b", "award of class first class distinction supplementary"),
    (r"\babsolute grading\b|\brelative grading\b|\bletter grade\b|\bgrade point\b", "grading process absolute relative table"),
    (r"\bbetterment\b|\bimprove (?:my )?grade\b", "betterment examination improvement honors"),
    (r"\bminor\b|\bdouble major\b|\bsecond major\b", "minor double major additional credits"),
    (r"\bsummer\s+(?:term|semester|credit|course|supply)\b", "summer term maximum credits register"),
    (r"\bpass\b|\bpassing\b", "pass minimum marks semester-in semester-end"),
    (r"\battendn?ce\b|\battendence\b", "attendance minimum requirement promotion semester-end"),
]

# Stopwords for query-term overlap checking in the out-of-scope gate
GATE_STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "is", "are", "was", "were", "be", "been", "being", "can", "could", "will",
    "would", "shall", "should", "may", "might", "do", "does", "did", "have",
    "has", "had", "the", "a", "an", "of", "in", "on", "at", "to", "for", "from",
    "by", "with", "about", "as", "into", "and", "or", "if", "not", "this", "that",
    "my", "me", "i", "we", "our", "you", "your", "it", "its", "there", "their",
    "they", "them", "under", "between", "get", "take", "taking", "need", "needed",
    "much", "many", "any", "all", "give", "tell", "explain", "list", "please",
    "kl", "klh", "university", "college", "student", "students", "rule", "rules",
    "policy", "policies", "regulation", "regulations", "document", "according",
}


def decompose_query(question: str) -> list[str]:
    """Deterministically decompose compound multi-part questions into focused sub-queries."""
    # Lightweight typo/shorthand normalization for student queries (e.g., "wat is min attendnce reqd")
    q = question.strip()
    norm_fixes = [
        (r"\battendnce\b|\battendence\b", "attendance"),
        (r"\breqd\b", "required"),
        (r"\bmin\b", "minimum"),
        (r"\bmax\b", "maximum"),
        (r"\bwat\b", "what"),
        (r"\bsem\b", "semester"),
        (r"\bexams?\b", "examination"),
        (r"\bsuppl[iy]\b", "supplementary"),
        (r"\bper\s*cent\b", "percent"),
    ]
    q_norm = q
    for pat, rep in norm_fixes:
        q_norm = re.sub(pat, rep, q_norm, flags=re.IGNORECASE)
    subqueries: list[str] = [q_norm]

    # Split on multiple '?' sentences
    q_parts = [p.strip() for p in re.split(r"\?\s+", q) if p.strip()]
    if len(q_parts) > 1:
        for p in q_parts:
            p_clean = p.rstrip("?").strip()
            if len(p_clean.split()) >= 3:
                subqueries.append(p_clean)

    # Split on coordinating clauses inside a single question
    clause_splits = re.split(
        r",\s*(?:and\s+(?:how|what|when|who|does|do|is|are|will|can)|or\s+for)\s+|\s+and\s+(?:how|what|when|who|does|will|in\s+the)\s+",
        q,
        flags=re.IGNORECASE,
    )
    if len(clause_splits) > 1:
        for c in clause_splits:
            c_clean = c.strip(" ?.,")
            if len(c_clean.split()) >= 3 and c_clean.lower() != q.lower():
                subqueries.append(c_clean)

    # Append domain-expanded variant if synonyms match
    extras: list[str] = []
    q_lower = q.lower()
    for pat, exp in SYNONYM_MAP:
        if re.search(pat, q_lower):
            extras.append(exp)
    if extras:
        subqueries.append(re.sub(r"[?.,!]+", " ", q_norm).strip() + " " + " ".join(extras))

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for sq in subqueries:
        key = re.sub(r"\s+", " ", sq.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            unique.append(sq)
    return unique[:5]


class HybridRetriever:
    def __init__(self, index_path=None):
        self.index_path = index_path or (config.INDEX_DIR / "hybrid_index.pkl")
        self.chunks: list[dict[str, Any]] = []
        self.bm25 = None
        self.word_vectorizer = None
        self.word_matrix = None
        self.char_vectorizer = None
        self.char_matrix = None
        self._load()

    def _load(self) -> None:
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"Hybrid index not found at {self.index_path}. Run `python -m backend.ingest` first."
            )
        with open(self.index_path, "rb") as f:
            payload = pickle.load(f)
        self.chunks = payload["chunks"]
        self.bm25 = payload["bm25"]
        self.word_vectorizer = payload["word_vectorizer"]
        self.word_matrix = payload["word_matrix"]
        self.char_vectorizer = payload["char_vectorizer"]
        self.char_matrix = payload["char_matrix"]

        # Precompute lowercased full text for fast term-overlap gate
        self._chunk_text_lower = [
            f"{c['section']} {c.get('subsection') or ''} {c['text']}".lower()
            for c in self.chunks
        ]
        # Build doc-level vocabulary for exact OOS keyword detection
        self._vocab = set(self.word_vectorizer.vocabulary_.keys())

    def _content_terms(self, query: str) -> list[str]:
        tokens = re.findall(r"[a-z0-9]+%?", query.lower())
        return [t for t in tokens if t not in GATE_STOPWORDS and len(t) >= 3]

    def retrieve(
        self,
        question: str,
        top_k_retrieve: int | None = None,
        top_k_final: int | None = None,
        rrf_k: int | None = None,
    ) -> tuple[list[RetrievedChunk], list[str], float, bool, str]:
        """Run multi-channel hybrid retrieval with RRF fusion and relevance gating.

        Returns: (top_chunks, subqueries, top_hybrid_score, gate_passed, gate_reason)
        """
        k_ret = top_k_retrieve or config.TOP_K_RETRIEVE
        k_fin = top_k_final or config.TOP_K_FINAL
        k_rrf = rrf_k or config.RRF_K
        n_docs = len(self.chunks)

        subqueries = decompose_query(question)

        rrf_scores = np.zeros(n_docs, dtype=np.float64)
        best_bm25 = np.zeros(n_docs, dtype=np.float64)
        best_word = np.zeros(n_docs, dtype=np.float64)
        best_char = np.zeros(n_docs, dtype=np.float64)
        matched_sqs: dict[int, set[str]] = {i: set() for i in range(n_docs)}

        for sq_idx, sq in enumerate(subqueries):
            weight = 1.25 if sq_idx == 0 else 0.90

            # Channel 1: BM25Okapi
            q_toks = _tokenize_bm25(sq)
            if q_toks:
                bm25_raw = np.asarray(self.bm25.get_scores(q_toks), dtype=np.float64)
                bm25_max = bm25_raw.max() if bm25_raw.max() > 0 else 1.0
                bm25_norm = bm25_raw / bm25_max
                best_bm25 = np.maximum(best_bm25, bm25_norm)
                bm25_order = np.argsort(bm25_raw)[::-1][:k_ret]
                for rank, doc_idx in enumerate(bm25_order):
                    if bm25_raw[doc_idx] > 0:
                        rrf_scores[doc_idx] += weight * (1.0 / (k_rrf + rank + 1))
                        matched_sqs[int(doc_idx)].add(sq[:48])

            # Channel 2: Word TF-IDF (1,2)-gram cosine similarity
            q_word = self.word_vectorizer.transform([sq])
            word_sim = cosine_similarity(q_word, self.word_matrix).ravel()
            best_word = np.maximum(best_word, word_sim)
            word_order = np.argsort(word_sim)[::-1][:k_ret]
            for rank, doc_idx in enumerate(word_order):
                if word_sim[doc_idx] > 0.01:
                    rrf_scores[doc_idx] += weight * (1.0 / (k_rrf + rank + 1))
                    matched_sqs[int(doc_idx)].add(sq[:48])

            # Channel 3: Char-WB TF-IDF (3,5)-gram cosine similarity (fuzzy/acronym robustness)
            q_char = self.char_vectorizer.transform([sq])
            char_sim = cosine_similarity(q_char, self.char_matrix).ravel()
            best_char = np.maximum(best_char, char_sim)
            char_order = np.argsort(char_sim)[::-1][:k_ret]
            for rank, doc_idx in enumerate(char_order):
                if char_sim[doc_idx] > 0.03:
                    rrf_scores[doc_idx] += weight * 0.65 * (1.0 / (k_rrf + rank + 1))

        # Slight multi-subquery synergy bonus
        for idx in range(n_docs):
            if len(matched_sqs[idx]) >= 2:
                rrf_scores[idx] *= 1.0 + 0.06 * min(len(matched_sqs[idx]) - 1, 3)

        # Combine with normalized direct similarity for crisp tie-breaking & confidence scoring
        max_rrf = rrf_scores.max() if rrf_scores.max() > 0 else 1.0
        final_scores = (
            0.60 * (rrf_scores / max_rrf)
            + 0.25 * best_word
            + 0.15 * best_char
        )

        # Select top candidates, guaranteeing atomic image tables rank well when grading/table asked
        top_indices = np.argsort(final_scores)[::-1][:k_fin]

        # Cross-page continuation neighbor expansion:
        # Never sever a rule description (e.g., "Clause 3: ..." at bottom of p.21)
        # from its Penalty at the top of p.22!
        selected_indices = list(int(i) for i in top_indices)
        selected_set = set(selected_indices)
        for idx in list(selected_indices[:4]):
            txt_tail = self.chunks[idx]["text"].strip()
            txt_head = txt_tail[:60].lower()
            cur_page = self.chunks[idx]["printed_page"]
            # If chunk ends with a Clause/rule header without Penalty, pull first chunk of next page
            if re.search(r"Clause\s+\d+:(?:(?!Penalty:).){0,260}$", txt_tail, re.DOTALL):
                for j, nc in enumerate(self.chunks):
                    if nc["printed_page"] == cur_page + 1 and j not in selected_set and nc["chunk_id"].endswith("_01"):
                        selected_indices.append(j)
                        selected_set.add(j)
                        break
            # If chunk starts directly with "Penalty:", pull last prose chunk of previous page
            if txt_head.startswith("penalty:"):
                prev_candidates = [j for j, pc in enumerate(self.chunks) if pc["printed_page"] == cur_page - 1 and pc["content_type"] == "text"]
                if prev_candidates and prev_candidates[-1] not in selected_set:
                    selected_indices.append(prev_candidates[-1])
                    selected_set.add(prev_candidates[-1])

        # Guarantee p.16 Vision-OCR grading tables appear when grading table is asked
        ql = question.lower()
        if any(kw in ql for kw in ("absolute grading", "relative grading", "letter grade", "grade point")):
            for idx, c in enumerate(self.chunks):
                if c["content_type"] == "table_image" and c["printed_page"] == 16 and idx not in selected_set:
                    selected_indices.append(idx)
                    selected_set.add(idx)

        results: list[RetrievedChunk] = []
        for idx in selected_indices[: k_fin + 2]:
            c = self.chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    section=c["section"],
                    subsection=c.get("subsection"),
                    printed_page=c["printed_page"],
                    pdf_page=c["pdf_page"],
                    content_type=c["content_type"],
                    text=c["text"],
                    bm25_score=round(float(best_bm25[idx]), 4),
                    vector_score=round(float(best_word[idx]), 4),
                    char_score=round(float(best_char[idx]), 4),
                    rrf_score=round(float(rrf_scores[idx]), 5),
                    final_score=round(float(final_scores[idx]), 4),
                    matched_subqueries=sorted(matched_sqs[int(idx)]),
                )
            )

        # --- Layer 1 Out-of-Scope Relevance Gate ---
        # Check against normalized query too so typos like "attendnce" still pass cleanly
        q_gate = subqueries[0] if subqueries else question
        content_terms = self._content_terms(q_gate)
        in_vocab_terms = [t for t in content_terms if t in self._vocab]
        vocab_ratio = (len(in_vocab_terms) / len(content_terms)) if content_terms else 0.0
        max_word_sim = float(best_word.max()) if len(best_word) else 0.0
        max_char_sim = float(best_char.max()) if len(best_char) else 0.0

        # Also check if top chunks cover meaningful content terms
        top_text = " ".join(self._chunk_text_lower[int(i)] for i in selected_indices[:4])
        covered_terms = [t for t in content_terms if t in top_text]
        coverage_ratio = (len(covered_terms) / len(content_terms)) if content_terms else 0.0

        # Exact-vocab short-circuit: if every content word is genuinely in the doc AND in top chunks
        # (e.g., "what is the role of mentor mentee", "what are special purpose semesters"), do not false-reject!
        strong_exact_match = vocab_ratio >= 0.99 and coverage_ratio >= 0.99 and max_word_sim >= 0.10 or (
            vocab_ratio >= 0.90 and coverage_ratio >= 0.75 and max_word_sim >= 0.16
        )

        # If a paraphrase synonym expanded the query strongly (e.g., "chits" -> "malpractice", "someone else write" -> "impersonation"), allow!
        synonym_triggered = len(subqueries) > 1 and any("malpractice" in sq or "impersonation" in sq or "condonation" in sq for sq in subqueries[1:])

        gate_passed = True
        gate_reason = f"max_word={max_word_sim:.3f}, max_char={max_char_sim:.3f}, vocab_ratio={vocab_ratio:.2f}, coverage={coverage_ratio:.2f}"

        if len(content_terms) == 0:
            gate_passed = False
            gate_reason = "No meaningful query terms found."
        elif strong_exact_match or (synonym_triggered and max_word_sim >= 0.12):
            gate_passed = True
            gate_reason = f"Strong domain match ({gate_reason})"
        elif coverage_ratio == 0.0:
            gate_passed = False
            gate_reason = f"Zero query-term coverage in top passages ({gate_reason})"
        elif max_word_sim < 0.11:
            gate_passed = False
            gate_reason = f"Low word similarity to any regulation ({gate_reason})"
        elif max_char_sim < 0.20 and max_word_sim < 0.28:
            gate_passed = False
            gate_reason = f"Low semantic/char alignment with document ({gate_reason})"
        elif vocab_ratio == 0.0 and max_char_sim < 0.25:
            gate_passed = False
            gate_reason = f"Query terms absent from document vocabulary ({gate_reason})"
        elif len(content_terms) >= 2 and coverage_ratio < 0.25 and max_word_sim < 0.18:
            gate_passed = False
            gate_reason = f"Insufficient query-term coverage in top passages ({gate_reason})"

        top_score = round(max_word_sim, 4)
        return results, subqueries, top_score, gate_passed, gate_reason
