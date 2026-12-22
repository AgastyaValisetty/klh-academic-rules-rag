"""Automated RAG evaluation harness for KLH Academic Rules Assistant.

Scores:
1. Retrieval Hit@K (printed page match on handout & unseen queries)
2. End-to-end Answer Keyword Coverage
3. Citation Accuracy (verified printed page numbers only)
4. Out-of-Scope Abstention Rate (zero hallucinations)
5. Latency & Model Fallback Telemetry
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.rag_pipeline import RAGPipeline


async def run_eval(retrieval_only: bool = False) -> None:
    cases_path = ROOT / "eval" / "test_cases.json"
    with open(cases_path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    pipe = RAGPipeline()
    results = []

    print(f"Running evaluation on {len(cases)} test cases (retrieval_only={retrieval_only})...\n")
    for tc in cases:
        tid = tc["id"]
        cat = tc["category"]
        q = tc["question"]
        expected_pages = set(tc["expected_pages"])
        t0 = time.perf_counter()

        chunks, subqs, top_score, gate_passed, gate_reason = pipe.retriever.retrieve(q)
        retrieved_pages = sorted({c.printed_page for c in chunks})
        hit = (len(expected_pages & set(retrieved_pages)) > 0) if expected_pages else (not gate_passed)

        rec = {
            "id": tid,
            "category": cat,
            "question": q,
            "expected_pages": sorted(expected_pages),
            "retrieved_pages": retrieved_pages,
            "gate_passed": gate_passed,
            "top_score": top_score,
            "retrieval_hit": hit,
            "subqueries": subqs,
        }

        if not retrieval_only:
            resp = await pipe.answer(q, include_debug=True)
            ans_lower = resp.answer.lower()
            cited_pages = sorted({c.printed_page for c in resp.citations})
            kw_hits = [k for k in tc["must_contain"] if k.lower() in ans_lower]
            kw_ok = (len(kw_hits) == len(tc["must_contain"])) if tc["must_contain"] else True
            if cat == "out_of_scope":
                oos_ok = resp.status == "not_found"
                rec["oos_abstained"] = oos_ok
                rec["kw_ok"] = oos_ok
                rec["cite_hit"] = True
            else:
                rec["oos_abstained"] = None
                rec["kw_ok"] = kw_ok
                rec["cite_hit"] = len(expected_pages & set(cited_pages)) > 0
            rec["status"] = resp.status
            rec["cited_pages"] = cited_pages
            rec["model_used"] = resp.debug.model_used if resp.debug else ""
            rec["citation_check_passed"] = resp.debug.citation_check_passed if resp.debug else False
            rec["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            rec["answer_preview"] = resp.answer[:240].replace("\n", " ")

        results.append(rec)
        flag = "PASS" if (rec.get("kw_ok", hit) and hit if not retrieval_only else hit) else "CHECK"
        print(
            f"[{flag:5s}] {tid:4s} ({cat:12s}) | exp={sorted(expected_pages)} | ret={retrieved_pages} | "
            f"gate={str(gate_passed):5s} | top={top_score:.3f}"
            + (f" | status={rec['status']} | cited={rec['cited_pages']} | model={rec['model_used']}" if not retrieval_only else "")
        )

    # Summary
    in_scope = [r for r in results if r["category"] != "out_of_scope"]
    oos = [r for r in results if r["category"] == "out_of_scope"]
    ret_acc = sum(1 for r in in_scope if r["retrieval_hit"]) / len(in_scope) * 100

    report_lines = [
        "# RAG Evaluation Report — KLH Academic Rules Assistant",
        "",
        f"- **Mode:** `{'Retrieval-Only' if retrieval_only else 'Full End-to-End (Retrieval + OpenRouter LLM)'}`",
        f"- **In-Scope Retrieval Hit@K (Printed Page):** {ret_acc:.1f}% ({sum(1 for r in in_scope if r['retrieval_hit'])}/{len(in_scope)})",
    ]
    if not retrieval_only:
        cite_acc = sum(1 for r in in_scope if r["cite_hit"]) / len(in_scope) * 100
        kw_acc = sum(1 for r in in_scope if r["kw_ok"]) / len(in_scope) * 100
        oos_acc = sum(1 for r in oos if r["oos_abstained"]) / len(oos) * 100
        ver_acc = sum(1 for r in in_scope if r["citation_check_passed"]) / len(in_scope) * 100
        report_lines += [
            f"- **Citation Page Accuracy:** {cite_acc:.1f}% ({sum(1 for r in in_scope if r['cite_hit'])}/{len(in_scope)})",
            f"- **Key Fact Coverage:** {kw_acc:.1f}% ({sum(1 for r in in_scope if r['kw_ok'])}/{len(in_scope)})",
            f"- **Verified Grounding Check Pass Rate:** {ver_acc:.1f}%",
            f"- **Out-of-Scope Abstention Rate:** {oos_acc:.1f}% ({sum(1 for r in oos if r['oos_abstained'])}/{len(oos)})",
        ]
    else:
        gate_acc = sum(1 for r in oos if not r["gate_passed"]) / len(oos) * 100
        report_lines.append(f"- **Out-of-Scope Gate Block Rate (Layer 1):** {gate_acc:.1f}% ({sum(1 for r in oos if not r['gate_passed'])}/{len(oos)})")

    report_lines += ["", "| ID | Category | Expected p. | Retrieved p. | Gate | Top Score | Status | Cited p. |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        report_lines.append(
            f"| {r['id']} | {r['category']} | {r['expected_pages']} | {r['retrieved_pages']} | "
            f"{r['gate_passed']} | {r['top_score']:.3f} | {r.get('status','-')} | {r.get('cited_pages','-')} |"
        )

    out_md = ROOT / "eval" / "report.md"
    out_md.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    out_json = ROOT / "eval" / "results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved report to {out_md}")


if __name__ == "__main__":
    asyncio.run(run_eval(retrieval_only="--retrieval-only" in sys.argv))
