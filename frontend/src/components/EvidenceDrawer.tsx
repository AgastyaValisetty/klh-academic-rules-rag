import { useEffect, useState } from "react";
import { X, FileText, Image as ImageIcon, ZoomIn, ZoomOut, CheckCircle2, Table2 } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Citation } from "../types";
import { fetchChunk } from "../lib/api";

interface Props {
  citation: Citation | null;
  onClose: () => void;
}

export function EvidenceDrawer({ citation, onClose }: Props) {
  const [tab, setTab] = useState<"page" | "passage">("page");
  const [zoom, setZoom] = useState(1);
  const [fullText, setFullText] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setZoom(1);
    setFullText(null);
    if (!citation || citation.chunk_id.startsWith("page-only")) return;
    setLoading(true);
    fetchChunk(citation.chunk_id)
      .then((c) => setFullText(c.text))
      .catch(() => setFullText(citation.excerpt))
      .finally(() => setLoading(false));
  }, [citation]);

  if (!citation) return null;

  return (
    <aside className="fixed inset-y-0 right-0 z-40 flex w-full max-w-xl flex-col border-l border-zinc-800 bg-[#0d0d0f] shadow-2xl">
      {/* Header */}
      <div className="flex items-start justify-between gap-3 border-b border-zinc-800/90 px-5 py-4">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-400 ring-1 ring-emerald-500/25">
              <CheckCircle2 className="h-3 w-3" />
              Verified
            </span>
            <span className="rounded-md bg-zinc-900 px-2 py-0.5 font-mono text-[11px] text-zinc-200 ring-1 ring-zinc-800">
              p.{citation.printed_page}
            </span>
            <span className="font-mono text-[11px] text-zinc-500">
              PDF {citation.pdf_page}
            </span>
            {citation.content_type === "table_image" && (
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/10 px-2 py-0.5 text-[11px] font-medium text-amber-400 ring-1 ring-amber-500/25">
                <Table2 className="h-3 w-3" />
                OCR Table
              </span>
            )}
          </div>
          <h3 className="mt-2 truncate text-sm font-semibold tracking-tight text-zinc-100">
            {citation.section}
          </h3>
          {citation.subsection && (
            <p className="truncate text-xs text-zinc-500">{citation.subsection}</p>
          )}
        </div>
        <button
          onClick={onClose}
          className="rounded-md p-1.5 text-zinc-500 transition hover:bg-zinc-900 hover:text-zinc-100"
          title="Close evidence panel"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Tabs & Zoom */}
      <div className="flex items-center justify-between border-b border-zinc-800/90 px-5 py-2.5">
        <div className="flex gap-1 rounded-lg bg-zinc-900 p-0.5 ring-1 ring-zinc-800">
          <button
            onClick={() => setTab("page")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
              tab === "page"
                ? "bg-zinc-100 text-zinc-950"
                : "text-zinc-400 hover:text-zinc-100"
            }`}
          >
            <ImageIcon className="h-3.5 w-3.5" />
            PDF Page
          </button>
          <button
            onClick={() => setTab("passage")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
              tab === "passage"
                ? "bg-zinc-100 text-zinc-950"
                : "text-zinc-400 hover:text-zinc-100"
            }`}
          >
            <FileText className="h-3.5 w-3.5" />
            Extracted Passage
          </button>
        </div>

        {tab === "page" && (
          <div className="flex items-center gap-1">
            <button
              onClick={() => setZoom((z) => Math.max(0.75, +(z - 0.25).toFixed(2)))}
              className="rounded-md p-1.5 text-zinc-400 transition hover:bg-zinc-900 hover:text-zinc-100"
              title="Zoom out"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <span className="w-11 text-center font-mono text-[11px] text-zinc-400">
              {Math.round(zoom * 100)}%
            </span>
            <button
              onClick={() => setZoom((z) => Math.min(2.25, +(z + 0.25).toFixed(2)))}
              className="rounded-md p-1.5 text-zinc-400 transition hover:bg-zinc-900 hover:text-zinc-100"
              title="Zoom in"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </div>

      {/* Body */}
      <div className="flex-1 overflow-auto bg-[#0a0a0b] p-4">
        {tab === "page" ? (
          <div className="flex justify-center overflow-auto">
            <img
              src={citation.page_image_url}
              alt={`KLH Document Printed Page ${citation.printed_page}`}
              style={{ width: `${zoom * 100}%`, maxWidth: "none" }}
              className="rounded-md border border-zinc-800 bg-white shadow-lg transition-all"
            />
          </div>
        ) : (
          <div className="rounded-lg border border-zinc-800 bg-[#111113] p-4">
            <div className="mb-3 flex items-center justify-between border-b border-zinc-800/80 pb-2 text-[11px] text-zinc-500">
              <span className="font-mono">{citation.chunk_id}</span>
              <span className="font-mono">{citation.content_type}</span>
            </div>
            {loading ? (
              <div className="py-8 text-center text-xs text-zinc-500">Loading passage…</div>
            ) : (
              <div className="rag-prose">
                <ReactMarkdown remarkPlugins={[remarkGfm]}>
                  {fullText || citation.excerpt}
                </ReactMarkdown>
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
