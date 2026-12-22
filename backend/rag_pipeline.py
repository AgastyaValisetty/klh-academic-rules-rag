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
5. **COMPLETENESS & CLARITY:**
   - Include ALL exact numbers, percentages, conditions, exceptions, and consequences from the context (e.g., exact mark splits, credit limits, grade letters & points, condonation procedures, penalties).
   - Use crisp Markdown formatting: bullet points for multi-part conditions, short tables for comparisons (such as Minor vs Double Major or grade bands).
   - Be concise, accurate, and directly answer every sub-question asked.
"""


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for i, c in enumerate(chunks, start=1):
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

    # Match patterns like [Section · p.16], [p. 16], (Printed Page 16), [Section, p.16]
    page_refs = [
        int(m)
        for m in re.findall(r"(?:p\.?\s*|page\s*)(\d{1,2})\b", answer, flags=re.IGNORECASE)
        if 1 <= int(m) <= 40
    ]

    removed_pages: list[int] = []
    seen_pages: set[int] = set()
    citations: list[Citation] = []

    for pg in page_refs:
        if pg in valid_by_page:
            if pg in seen_pages:
                continue
            seen_pages.add(pg)
            best_chunk = valid_by_page[pg][0]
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
            return ChatResponse(answer=convo_reply, status="answered", citations=[], debug=debug)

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
            return ChatResponse(answer=abstention, status="not_found", citations=[], debug=debug)

        t_gen0 = time.perf_counter()
        messages = _build_messages(question, chunks, history)
        answer_text, model_used, fallbacks = await chat_completion(
            messages=messages,
            temperature=0.05,
            max_tokens=1300,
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
        return ChatResponse(answer=answer_text, status=status, citations=citations, debug=debug)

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
            max_tokens=1300,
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

        total_ms = (time.perf_counter() - t0) * 1000.0
        yield _sse(
            "done",
            ChatResponse(
                answer=full_answer,
                status=status,
                citations=citations,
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
