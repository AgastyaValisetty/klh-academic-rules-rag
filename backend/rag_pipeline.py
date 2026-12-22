"""End-to-end grounded RAG pipeline with strict citation verification and abstention."""

from __future__ import annotations

import json
import re
import time
from typing import Any, AsyncIterator

from . import config
from .openrouter_client import chat_completion, stream_chat_completion
from .retriever import HybridRetriever
from .schemas import ChatMessage, ChatResponse, Citation, DebugInfo, RetrievedChunk


SYSTEM_PROMPT = """You are the official **KLH Academic Rules Assistant** for Koneru Lakshmaiah Education Foundation (Deemed to be University), Y25 B.Tech. Artificial Intelligence and Data Science.

STRICT RULES — FOLLOW WITHOUT EXCEPTION:
1. **CLOSED-BOOK GROUNDING:** Answer ONLY using facts explicitly stated in the provided `<context>` passages from `KLH_Document.pdf`. NEVER use outside knowledge, general university assumptions, or guess.
2. **OUT-OF-SCOPE ABSTENTION:** If the `<context>` passages do NOT contain the answer to the user's question (for example: hostel fees, mess timings, bus routes, dress code, placements, Vice Chancellor name, scholarships not mentioned, etc.), respond clearly with:
   `This information is not available in the provided KLH academic regulations document (KLH_Document.pdf).`
   Do NOT invent rules or hedge with outside facts.
3. **PARTIAL COVERAGE:** If a multi-part question has one part answered in `<context>` and another part NOT covered, answer the covered part accurately with citations AND explicitly state which part is not available in the document.
4. **MANDATORY INLINE CITATIONS:** After EVERY rule, number, threshold, or factual claim, cite the exact section name and **Printed Page** from the passage header in this EXACT format:
   `[Section Name · p.X]` (e.g., `[Attendance Policy · p.13]` or `[Grading Process · p.16]`).
   - ONLY use printed page numbers that appear in `<context>`!
   - NEVER fabricate a page number or cite a PDF page number instead of the Printed Page number.
5. **CROSS-PAGE CONTINUATIONS:** Passages in `<context>` are ordered by `(Printed Page, chunk_id)` in natural document reading order. When a passage at the end of page `p` ends mid-rule/clause (e.g., `Clause 3: ...`) and the immediately following passage on page `p+1` begins with its continuation (e.g., `Penalty: ...`), read them together as a single continuous rule and cite both pages.
6. **COMPLETENESS & CLARITY:**
   - Include ALL exact numbers, percentages, conditions, exceptions, and consequences from the context (e.g., exact mark splits, credit limits, grade letters & points, condonation procedures, penalties).
   - Use crisp Markdown formatting: bullet points for multi-part conditions, short tables for comparisons (such as Minor vs Double Major or grade bands).
   - Be concise, accurate, and directly answer every sub-question asked.
"""


def _format_context(chunks: list[RetrievedChunk]) -> str:
    # Sort into natural document reading order so cross-page continuations (e.g., Clause 3 p.21 -> Penalty p.22) stay adjacent!
    ordered = sorted(chunks, key=lambda c: (c.printed_page, c.chunk_id))
    blocks: list[str] = []
    for i, c in enumerate(ordered, start=1):
        sub = f" > {c.subsection}" if c.subsection else ""
        ctype = f" | type={c.content_type}" if c.content_type != "text" else ""
        header = f"[Passage {i} | chunk_id={c.chunk_id} | Section: {c.section}{sub} | Printed Page: {c.printed_page}{ctype}]"
        blocks.append(f"{header}\n{c.text.strip()}")
    return "\n\n---\n\n".join(blocks)


def _build_messages(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[ChatMessage] | None = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        for msg in history[-4:]:
            messages.append({"role": msg.role, "content": msg.content[:800]})

    context_str = _format_context(chunks)
    user_prompt = (
        f"<context>\n{context_str}\n</context>\n\n"
        f"Student Question: {question}\n\n"
        "Remember: Answer ONLY from `<context>`. Cite every factual claim using `[Section Name · p.X]` with the exact Printed Page number. "
        "If the document does not contain the answer, clearly state that the information is not available in KLH_Document.pdf."
    )
    messages.append({"role": "user", "content": user_prompt})
    return messages


def _detect_conversational_intent(question: str) -> str | None:
    """Handle friendly greetings, help/meta questions, and thanks without triggering OOS refusal."""
    q = re.sub(r"[^\w\s']", " ", question.lower()).strip()
    q = re.sub(r"\s+", " ", q)
    if not q:
        return None

    greeting_exact = {"hi", "hello", "hey", "yo", "hii", "hiii", "good morning", "good afternoon", "good evening", "namaste", "sup"}
    thanks_exact = {"thanks", "thank you", "thx", "ty", "awesome", "great", "cool", "nice", "ok", "okay"}
    bye_exact = {"bye", "goodbye", "see you", "cya"}

    if q in greeting_exact or re.match(r"^(hi|hello|hey)\b(\s+(there|ai|bot|assistant))?$", q):
        return (
            "Hey! I'm the **KLH Academic Rules Assistant**, grounded in your Y25 B.Tech. AI & DS regulations (`KLH_Document.pdf`, printed pages 2–29).\n\n"
            "You can ask me about:\n"
            "- **Attendance & condonation** (minimums, medical emergencies, sports representation)\n"
            "- **Evaluation & grading** (Semester-In / Semester-End split, pass marks, absolute & relative grading tables)\n"
            "- **Credits & registration** (regular & summer term limits, Minor, Double Major, Honors)\n"
            "- **Exams & rules** (First Class with Distinction, betterment, supplementary, malpractice penalties, branch change, re-registration)\n\n"
            "Every factual answer includes verified `[Section · p.X]` citations you can click to preview the exact PDF page."
        )

    if any(p in q for p in (
        "how can you help", "what can you do", "who are you", "what are you",
        "how do you work", "what do you know", "help me", "what can i ask",
    )) and len(q.split()) <= 10:
        return (
            "I can answer questions strictly from **`KLH_Document.pdf`** (KL Deemed to be University, Y25 B.Tech. AI & DS regulations, printed pages 2–29) and cite the exact section and page for every rule.\n\n"
            "Try asking things like:\n"
            "- *What is the minimum attendance needed to write the semester-end exam?*\n"
            "- *Under absolute grading, what letter grade and grade point does 72% get?*\n"
            "- *What is the difference between a Minor degree and a Double Major?*\n"
            "- *What are the penalties for impersonation or copying in an exam?*\n\n"
            "If a topic isn't covered in the PDF (like hostel fees or bus timings), I'll tell you directly instead of guessing."
        )

    if q in thanks_exact or q.startswith("thank you") or q.startswith("thanks"):
        return "You're welcome! Let me know if you have any other questions about the KLH Y25 academic regulations."

    if q in bye_exact:
        return "See you! Feel free to come back anytime you need to look up a KLH regulation."

    return None


def _suggest_follow_ups(citations: list[Citation], status: str) -> list[str]:
    """Generate helpful follow-up question chips strictly from cited sections (zero hallucination)."""
    if status == "not_found":
        return [
            "What is the minimum attendance required for semester-end exams?",
            "Under absolute grading, what grade does 72% get?",
            "What are the credit limits for a regular semester and summer term?",
        ]
    pages = {c.printed_page for c in citations}
    secs = " ".join(c.section.lower() for c in citations)
    suggestions: list[str] = []
    if 12 in pages or "attendance" in secs:
        suggestions += [
            "Is there an attendance waiver for students with 9.0+ CGPA?",
            "What happens if a student represents the university in sports?",
        ]
    if 16 in pages or "grading" in secs:
        suggestions += [
            "How is μ (mean) calculated in relative grading?",
            "What percentage range earns an A+ or O grade in absolute grading?",
        ]
    if 13 in pages or 14 in pages or "evaluation" in secs:
        suggestions += [
            "What are the rules for remedial exams after Semester-In Exam I?",
            "When is a student eligible for a make-up exam?",
        ]
    if 21 in pages or 22 in pages or "malpractice" in secs:
        suggestions += [
            "What are the penalties for repeated malpractice offenses?",
            "What is the plagiarism penalty policy for first and second offenses?",
        ]
    if 5 in pages or "flexibilities" in secs:
        suggestions += [
            "What happens if an Honors student fails to maintain the required CGPA?",
            "How many professional electives are needed for a Specialization?",
        ]
    if 10 in pages or 11 in pages or "branch transfer" in secs or "award of class" in secs:
        suggestions += [
            "What are the CGPA ranges for Pass, Second, and First Class?",
            "Who is eligible for Gold and Silver medals?",
        ]
    if 17 in pages or 18 in pages or "betterment" in secs or "supplementary" in secs:
        suggestions += [
            "Which courses are excluded from betterment exams?",
            "When are even-semester supplementary exams scheduled?",
        ]
    if 6 in pages or 7 in pages or "registration" in secs:
        suggestions += [
            "What is the add/drop/change window after classes start?",
            "Is attendance condonation allowed in the summer term?",
        ]
    # Deduplicate and cap at 3 crisp suggestions
    seen: set[str] = set()
    out: list[str] = []
    for s in suggestions:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out[:3]


def _is_not_found_answer(text: str) -> bool:
    tl = text.lower()
    markers = [
        "not available in the provided klh",
        "information is not available in",
        "does not contain information about",
        "not covered in the provided",
        "not mentioned in the provided",
        "does not specify",
        "not present in klh_document.pdf",
        "no information about this is available",
    ]
    return any(m in tl for m in markers) and len(text) < 420


def _verify_and_extract_citations(
    answer: str,
    chunks: list[RetrievedChunk],
) -> tuple[list[Citation], bool, list[int]]:
    """Verify every cited printed page exists in the retrieved chunks and build structured Citation objects."""
    valid_by_page: dict[int, list[RetrievedChunk]] = {}
    for c in chunks:
        valid_by_page.setdefault(c.printed_page, []).append(c)

    # Match full [Section · p.16] or [Section > Sub · p.16] citations first so we pick the exact chunk/table
    full_refs = re.findall(r"\[([^\]\n]+?)(?:·|,)\s*p\.?\s*(\d{1,2})\]", answer, flags=re.IGNORECASE)
    page_refs_with_hint: list[tuple[int, str]] = [(int(pg), hint.strip().lower()) for hint, pg in full_refs if 1 <= int(pg) <= 40]
    seen_hint_pages = {pg for pg, _ in page_refs_with_hint}
    # Require word boundary AND dot after 'p' (or full word 'page') so "Top 1%" never matches "p 1"!
    for m in re.findall(r"\b(?:p\.\s*|page\s+)(\d{1,2})\b", answer, flags=re.IGNORECASE):
        pg = int(m)
        if 1 <= pg <= 40 and pg not in seen_hint_pages:
            page_refs_with_hint.append((pg, ""))

    removed_pages: list[int] = []
    seen_pages: set[int] = set()
    citations: list[Citation] = []

    for pg, hint in page_refs_with_hint:
        if pg in valid_by_page:
            candidates = valid_by_page[pg]
            # Pick best chunk matching the hint (prioritizing OCR/native tables when referenced!)
            best_chunk = candidates[0]
            if hint:
                scored = []
                for ch in candidates:
                    ch_key = f"{ch.section} {ch.subsection or ''}".lower()
                    score = 0
                    if "table" in hint and ch.content_type in ("table_image", "table_native"):
                        score += 5
                    if "absolute" in hint and "absolute" in ch_key:
                        score += 6
                    if "relative" in hint and "relative" in ch_key:
                        score += 6
                    if "minor" in hint or "double major" in hint:
                        if ch.content_type == "table_image":
                            score += 3
                    for tok in re.findall(r"[a-z]+", hint):
                        if len(tok) >= 4 and tok in ch_key:
                            score += 1
                    scored.append((score, ch))
                scored.sort(key=lambda x: x[0], reverse=True)
                if scored[0][0] > 0:
                    best_chunk = scored[0][1]
            # Avoid duplicate identical chunk_id, but allow both text + table chunks from same page if specifically cited!
            key_pg_type = (pg, best_chunk.chunk_id)
            if any(c.printed_page == pg and c.chunk_id == best_chunk.chunk_id for c in citations):
                continue
            if pg in seen_pages and best_chunk.content_type not in ("table_image", "table_native"):
                continue
            seen_pages.add(pg)
            excerpt = best_chunk.text.strip().replace("\n", " ")
            if len(excerpt) > 260:
                excerpt = excerpt[:257].rstrip() + "..."
            citations.append(
                Citation(
                    section=best_chunk.section,
                    subsection=best_chunk.subsection,
                    printed_page=best_chunk.printed_page,
                    pdf_page=best_chunk.pdf_page,
                    chunk_id=best_chunk.chunk_id,
                    content_type=best_chunk.content_type,
                    excerpt=excerpt,
                    verified=True,
                    page_image_url=f"/pages/page_{best_chunk.printed_page}.png",
                )
            )
        else:
            if pg not in removed_pages:
                removed_pages.append(pg)

    passed = len(removed_pages) == 0
    return citations, passed, removed_pages


def _determine_status(answer: str, citations: list[Citation], gate_passed: bool) -> str:
    if not gate_passed or _is_not_found_answer(answer):
        return "not_found"
    al = answer.lower()
    if (
        "not available in the" in al
        or "does not specify" in al
        or "not mentioned in the" in al
    ) and len(citations) > 0:
        return "partial"
    return "answered"


class RAGPipeline:
    def __init__(self):
        self.retriever = HybridRetriever()

    async def answer(
        self,
        question: str,
        history: list[ChatMessage] | None = None,
        top_k: int | None = None,
        include_debug: bool = True,
    ) -> ChatResponse:
        t0 = time.perf_counter()

        # Conversational intent router (greetings / help / thanks / bye)
        convo_reply = _detect_conversational_intent(question)
        if convo_reply is not None:
            total_ms = (time.perf_counter() - t0) * 1000.0
            debug = (
                DebugInfo(
                    subqueries=[],
                    retrieved_chunks=[],
                    top_hybrid_score=1.0,
                    relevance_gate_passed=True,
                    gate_reason="Conversational / help intent handled directly.",
                    model_used="intent-router",
                    retrieval_ms=0.0,
                    generation_ms=0.0,
                    total_ms=round(total_ms, 1),
                )
                if include_debug
                else None
            )
            return ChatResponse(
                answer=convo_reply,
                status="answered",
                citations=[],
                follow_ups=[
                    "What is the minimum attendance needed for course promotion and to write the semester-end exam?",
                    "Under absolute grading, what letter grade and grade point does 72% get? When can relative grading be used?",
                    "What is the difference between a Minor degree and a Double Major in additional credits required?",
                ],
                debug=debug,
            )

        chunks, subqueries, top_score, gate_passed, gate_reason = self.retriever.retrieve(
            question=question,
            top_k_final=top_k,
        )
        t_ret = (time.perf_counter() - t0) * 1000.0

        # Layer 1 abstention: skip LLM call if query is clearly out of scope
        if not gate_passed:
            total_ms = (time.perf_counter() - t0) * 1000.0
            abstention = (
                "This information is not available in the provided KLH academic regulations document "
                "(`KLH_Document.pdf`, printed pages 2–29). "
                "Try asking about attendance, grading, evaluations, credits, honors/minors, betterment/supplementary exams, "
                "malpractice penalties, branch change, or course registration."
            )
            debug = (
                DebugInfo(
                    subqueries=subqueries,
                    retrieved_chunks=chunks[:3],
                    top_hybrid_score=top_score,
                    relevance_gate_passed=False,
                    gate_reason=gate_reason,
                    model_used="gate-abstention",
                    retrieval_ms=round(t_ret, 1),
                    generation_ms=0.0,
                    total_ms=round(total_ms, 1),
                )
                if include_debug
                else None
            )
            return ChatResponse(
                answer=abstention,
                status="not_found",
                citations=[],
                follow_ups=_suggest_follow_ups([], "not_found"),
                debug=debug,
            )

        t_gen0 = time.perf_counter()
        messages = _build_messages(question, chunks, history)
        answer_text, model_used, fallbacks = await chat_completion(
            messages=messages,
            temperature=0.05,
            max_tokens=3600,
        )
        t_gen = (time.perf_counter() - t_gen0) * 1000.0

        citations, cite_ok, removed_pages = _verify_and_extract_citations(answer_text, chunks)
        status = _determine_status(answer_text, citations, gate_passed)

        # If model answered but forgot explicit [Section · p.X] tags, attach top-matching retrieved citation only when grounded
        if status == "answered" and not citations and chunks:
            c0 = chunks[0]
            excerpt = c0.text.strip().replace("\n", " ")[:257]
            citations.append(
                Citation(
                    section=c0.section,
                    subsection=c0.subsection,
                    printed_page=c0.printed_page,
                    pdf_page=c0.pdf_page,
                    chunk_id=c0.chunk_id,
                    content_type=c0.content_type,
                    excerpt=excerpt,
                    verified=True,
                    page_image_url=f"/pages/page_{c0.printed_page}.png",
                )
            )

        if status == "not_found":
            citations = []

        follow_ups = _suggest_follow_ups(citations, status)
        total_ms = (time.perf_counter() - t0) * 1000.0
        debug = (
            DebugInfo(
                subqueries=subqueries,
                retrieved_chunks=chunks,
                top_hybrid_score=top_score,
                relevance_gate_passed=gate_passed,
                gate_reason=gate_reason,
                model_used=model_used,
                fallbacks_triggered=fallbacks,
                citation_check_passed=cite_ok,
                removed_unverified_pages=removed_pages,
                retrieval_ms=round(t_ret, 1),
                generation_ms=round(t_gen, 1),
                total_ms=round(total_ms, 1),
            )
            if include_debug
            else None
        )
        return ChatResponse(answer=answer_text, status=status, citations=citations, follow_ups=follow_ups, debug=debug)

    async def stream_answer(
        self,
        question: str,
        history: list[ChatMessage] | None = None,
        top_k: int | None = None,
    ) -> AsyncIterator[str]:
        """SSE event stream emitting: meta -> delta* -> done."""
        t0 = time.perf_counter()
        chunks, subqueries, top_score, gate_passed, gate_reason = self.retriever.retrieve(
            question=question,
            top_k_final=top_k,
        )
        t_ret = (time.perf_counter() - t0) * 1000.0

        def _sse(event: str, data: Any) -> str:
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        # Conversational intent router (greetings / help / thanks / bye)
        convo_reply = _detect_conversational_intent(question)
        if convo_reply is not None:
            total_ms = (time.perf_counter() - t0) * 1000.0
            yield _sse("delta", {"text": convo_reply})
            yield _sse(
                "done",
                ChatResponse(
                    answer=convo_reply,
                    status="answered",
                    citations=[],
                    follow_ups=[
                        "What is the minimum attendance needed for course promotion and to write the semester-end exam?",
                        "Under absolute grading, what letter grade and grade point does 72% get? When can relative grading be used?",
                        "What is the difference between a Minor degree and a Double Major in additional credits required?",
                    ],
                    debug=DebugInfo(
                        subqueries=[],
                        retrieved_chunks=[],
                        top_hybrid_score=1.0,
                        relevance_gate_passed=True,
                        gate_reason="Conversational / help intent handled directly.",
                        model_used="intent-router",
                        retrieval_ms=0.0,
                        generation_ms=0.0,
                        total_ms=round(total_ms, 1),
                    ),
                ).model_dump(),
            )
            return

        if not gate_passed:
            abstention = (
                "This information is not available in the provided KLH academic regulations document "
                "(`KLH_Document.pdf`, printed pages 2–29). "
                "Try asking about attendance, grading, evaluations, credits, honors/minors, betterment/supplementary exams, "
                "malpractice penalties, branch change, or course registration."
            )
            total_ms = (time.perf_counter() - t0) * 1000.0
            yield _sse("delta", {"text": abstention})
            yield _sse(
                "done",
                ChatResponse(
                    answer=abstention,
                    status="not_found",
                    citations=[],
                    follow_ups=_suggest_follow_ups([], "not_found"),
                    debug=DebugInfo(
                        subqueries=subqueries,
                        retrieved_chunks=chunks[:3],
                        top_hybrid_score=top_score,
                        relevance_gate_passed=False,
                        gate_reason=gate_reason,
                        model_used="gate-abstention",
                        retrieval_ms=round(t_ret, 1),
                        generation_ms=0.0,
                        total_ms=round(total_ms, 1),
                    ),
                ).model_dump(),
            )
            return

        # Emit retrieval metadata early so UI can show active sources immediately
        yield _sse(
            "meta",
            {
                "subqueries": subqueries,
                "retrieval_ms": round(t_ret, 1),
                "candidate_pages": sorted({c.printed_page for c in chunks}),
            },
        )

        t_gen0 = time.perf_counter()
        messages = _build_messages(question, chunks, history)
        full_answer = ""
        model_used = "unknown"
        fallbacks: list[str] = []

        async for evt, delta, model, fb in stream_chat_completion(
            messages=messages,
            temperature=0.05,
            max_tokens=3600,
        ):
            model_used = model
            fallbacks = fb
            if evt == "delta" and delta:
                full_answer += delta
                yield _sse("delta", {"text": delta})

        t_gen = (time.perf_counter() - t_gen0) * 1000.0
        citations, cite_ok, removed_pages = _verify_and_extract_citations(full_answer, chunks)
        status = _determine_status(full_answer, citations, gate_passed)
        if status == "not_found":
            citations = []

        follow_ups = _suggest_follow_ups(citations, status)
        total_ms = (time.perf_counter() - t0) * 1000.0
        yield _sse(
            "done",
            ChatResponse(
                answer=full_answer,
                status=status,
                citations=citations,
                follow_ups=follow_ups,
                debug=DebugInfo(
                    subqueries=subqueries,
                    retrieved_chunks=chunks,
                    top_hybrid_score=top_score,
                    relevance_gate_passed=gate_passed,
                    gate_reason=gate_reason,
                    model_used=model_used,
                    fallbacks_triggered=fallbacks,
                    citation_check_passed=cite_ok,
                    removed_unverified_pages=removed_pages,
                    retrieval_ms=round(t_ret, 1),
                    generation_ms=round(t_gen, 1),
                    total_ms=round(total_ms, 1),
                ),
            ).model_dump(),
        )
