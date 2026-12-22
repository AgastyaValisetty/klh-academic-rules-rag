import { useState } from "react";
import { ChevronDown, ChevronRight, Cpu, ShieldCheck, ShieldAlert, Clock, Layers } from "lucide-react";
import type { DebugInfo, Citation } from "../types";

interface Props {
  debug: DebugInfo;
  onInspectChunk: (citation: Citation) => void;
}

export function RagInspector({ debug, onInspectChunk }: Props) {
  const [open, setOpen] = useState(false);
  const shortModel = debug.model_used.replace(/^[^/]+\//, "").replace(":free", "");

  return (
    <div className="mt-3.5 rounded-lg border border-zinc-800/90 bg-[#0d0d0f]">
      <button
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-xs text-zinc-500 transition hover:text-zinc-200"
      >
        <div className="flex min-w-0 items-center gap-3 overflow-hidden">
          <span className="inline-flex shrink-0 items-center gap-1 font-medium text-zinc-300">
            {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            Inspector
          </span>
          <span
            className="inline-flex max-w-[220px] items-center gap-1 truncate font-mono text-[11px] text-zinc-400"
            title={debug.model_used}
          >
            <Cpu className="h-3 w-3 shrink-0 text-zinc-500" />
            <span className="truncate">{shortModel.replace(/-a\d+b$/, "")}</span>
          </span>
          <span className="hidden shrink-0 items-center gap-1 font-mono text-[11px] text-zinc-500 sm:inline-flex">
            <Clock className="h-3 w-3" />
            {Math.round(debug.retrieval_ms)}ms / {Math.round(debug.total_ms)}ms
          </span>
          {debug.citation_check_passed ? (
            <span className="inline-flex shrink-0 items-center gap-1 text-[11px] text-emerald-400">
              <ShieldCheck className="h-3 w-3" />
              Verified
            </span>
          ) : (
            <span className="inline-flex shrink-0 items-center gap-1 text-[11px] text-amber-400">
              <ShieldAlert className="h-3 w-3" />
              Filtered p.{debug.removed_unverified_pages.join(",")}
            </span>
          )}
        </div>
        <span className="shrink-0 font-mono text-[10px] text-zinc-600">
          sim={debug.top_hybrid_score.toFixed(3)}
        </span>
      </button>

      {open && (
        <div className="space-y-3 border-t border-zinc-800/80 px-3 py-3 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`rounded-full px-2 py-0.5 text-[11px] font-medium ring-1 ${
                debug.relevance_gate_passed
                  ? "bg-emerald-500/10 text-emerald-400 ring-emerald-500/20"
                  : "bg-red-500/10 text-red-400 ring-red-500/20"
              }`}
            >
              Gate: {debug.relevance_gate_passed ? "PASS" : "BLOCKED"}
            </span>
            <span className="font-mono text-[11px] text-zinc-500">{debug.gate_reason}</span>
          </div>

          {debug.subqueries.length > 0 && (
            <div>
              <p className="mb-1.5 flex items-center gap-1 text-[11px] font-medium text-zinc-400">
                <Layers className="h-3 w-3" />
                Sub-queries ({debug.subqueries.length})
              </p>
              <div className="flex flex-wrap gap-1.5">
                {debug.subqueries.map((sq, i) => (
                  <span
                    key={i}
                    className="rounded-md border border-zinc-800 bg-zinc-900 px-2 py-0.5 text-[11px] text-zinc-300"
                  >
                    {sq}
                  </span>
                ))}
              </div>
            </div>
          )}

          {debug.fallbacks_triggered.length > 0 && (
            <div className="rounded-md border border-amber-500/20 bg-amber-500/10 p-2 text-[11px] text-amber-300">
              <strong>Failover ({debug.fallbacks_triggered.length}):</strong>{" "}
              {debug.fallbacks_triggered.map((f) => f.split(":")[0]).join(" → ")} →{" "}
              {debug.model_used}
            </div>
          )}

          {debug.retrieved_chunks.length > 0 && (
            <div className="overflow-x-auto rounded-md border border-zinc-800/70">
              <table className="w-full text-left text-[11px]">
                <thead className="bg-zinc-900/60">
                  <tr className="border-b border-zinc-800 text-zinc-500">
                    <th className="py-1.5 pl-2.5 pr-2 font-medium">Chunk</th>
                    <th className="py-1.5 pr-2 font-medium">Section</th>
                    <th className="py-1.5 pr-2 font-medium">Page</th>
                    <th className="py-1.5 pr-2 font-medium">BM25</th>
                    <th className="py-1.5 pr-2 font-medium">Word</th>
                    <th className="py-1.5 pr-2 font-medium">Char</th>
                    <th className="py-1.5 pr-3 text-right font-medium">Final</th>
                  </tr>
                </thead>
                <tbody>
                  {debug.retrieved_chunks.map((c) => (
                    <tr
                      key={c.chunk_id}
                      onClick={() =>
                        onInspectChunk({
                          section: c.section,
                          subsection: c.subsection,
                          printed_page: c.printed_page,
                          pdf_page: c.pdf_page,
                          chunk_id: c.chunk_id,
                          content_type: c.content_type,
                          excerpt: c.text.slice(0, 260),
                          verified: true,
                          page_image_url: `/pages/page_${c.printed_page}.png`,
                        })
                      }
                      className="cursor-pointer border-b border-zinc-800/50 transition last:border-none hover:bg-zinc-900"
                    >
                      <td className="py-1.5 pl-2.5 pr-2 font-mono text-zinc-200">{c.chunk_id}</td>
                      <td className="py-1.5 pr-2 text-zinc-400">
                        {c.section}
                        {c.content_type === "table_image" && (
                          <span className="ml-1.5 rounded bg-amber-500/15 px-1 py-0.2 text-[10px] text-amber-400">
                            OCR
                          </span>
                        )}
                      </td>
                      <td className="py-1.5 pr-2 font-mono text-zinc-300">p.{c.printed_page}</td>
                      <td className="py-1.5 pr-2 font-mono text-zinc-500">{c.bm25_score.toFixed(2)}</td>
                      <td className="py-1.5 pr-2 font-mono text-zinc-500">{c.vector_score.toFixed(2)}</td>
                      <td className="py-1.5 pr-2 font-mono text-zinc-500">{c.char_score.toFixed(2)}</td>
                      <td className="py-1.5 pr-3 text-right font-mono font-medium text-emerald-400">
                        {c.final_score.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
