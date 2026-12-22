import { useEffect, useState } from "react";
import {
  X,
  FileText,
  Image as ImageIcon,
  ZoomIn,
  ZoomOut,
  CheckCircle2,
  Table2,
  ChevronLeft,
  ChevronRight,
} from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ChunkRecord, Citation } from "../types";
import { fetchChunksByPage } from "../lib/api";

interface Props {
  citation: Citation | null;
  onClose: () => void;
  onNavigatePage: (page: number) => void;
}

const MIN_PAGE = 2;
const MAX_PAGE = 29;

function formatChunkForMarkdown(chunk: ChunkRecord): string {
  if (chunk.content_type === "table_image" || chunk.content_type === "table_native") {
    return chunk.text;
  }
  // Ensure clean visual paragraph separation for single-newline section headings inside PDF prose
  const lines = chunk.text.split("\n");
  if (lines.length >= 2 && lines[0].trim().length <= 65) {
    return `**${lines[0].trim()}**\n\n${lines.slice(1).join("\n")}`;
  }
  return chunk.text;
}

export function EvidenceDrawer({ citation, onClose, onNavigatePage }: Props) {
  const [tab, setTab] = useState<"page" | "passage">("page");
  const [zoom, setZoom] = useState(1);
  const [pageChunks, setPageChunks] = useState<ChunkRecord[]>([]);
  const [loading, setLoading] = useState(false);

  const curPage = citation?.printed_page ?? MIN_PAGE;

  useEffect(() => {
    setZoom(1);
    if (!citation) return;
    setLoading(true);
    fetchChunksByPage(citation.printed_page)
      .then((chunks) => {
        // Put the exact cited chunk first, followed by OCR/native tables, then remaining page chunks
        const sorted = [...chunks].sort((a, b) => {
          if (a.chunk_id === citation.chunk_id) return -1;
          if (b.chunk_id === citation.chunk_id) return 1;
          const rank = (t: string) => (t === "table_image" ? 0 : t === "table_native" ? 1 : 2);
          return rank(a.content_type) - rank(b.content_type);
        });
        setPageChunks(sorted);
      })
      .catch(() => setPageChunks([]))
      .finally(() => setLoading(false));
  }, [citation?.printed_page, citation?.chunk_id]);

  // Keyboard shortcuts: Esc closes, ArrowLeft/ArrowRight flip pages
  useEffect(() => {
    if (!citation) return;
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const inInput = target && ["INPUT", "TEXTAREA"].includes(target.tagName);
      if (e.key === "Escape") onClose();
      else if (!inInput && e.key === "ArrowLeft" && curPage > MIN_PAGE) onNavigatePage(curPage - 1);
      else if (!inInput && e.key === "ArrowRight" && curPage < MAX_PAGE) onNavigatePage(curPage + 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [citation, curPage, onClose, onNavigatePage]);

  if (!citation) return null;

  return (
    <>
      {/* Translucent click-outside backdrop */}
      <div
        onClick={onClose}
        className="fixed inset-0 z-30 bg-black/55 backdrop-blur-[1px]"
      />
      <aside className="fixed inset-y-0 right-0 z-40 flex w-full max-w-[min(40rem,94vw)] flex-col border-l border-zinc-800 bg-[#0d0d0f] shadow-2xl">
        {/* Header */}
        <div className="flex items-start justify-between gap-3 border-b border-zinc-800/90 px-5 py-4">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-400 ring-1 ring-emerald-500/25">
                <CheckCircle2 className="h-3 w-3" />
                Verified
              </span>
              <span className="rounded-md bg-zinc-900 px-2 py-0.5 font-mono text-[11px] text-zinc-200 ring-1 ring-zinc-800">
                p.{curPage}
              </span>
              <span className="font-mono text-[11px] text-zinc-500">
                PDF {curPage - 1}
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
            title="Close (Esc)"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Controls Bar: Tabs + Page Flip + Zoom */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800/90 px-4 py-2.5">
          <div className="flex gap-1 rounded-lg bg-zinc-900 p-0.5 ring-1 ring-zinc-800">
            <button
              onClick={() => setTab("page")}
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition ${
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
              className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition ${
                tab === "passage"
                  ? "bg-zinc-100 text-zinc-950"
                  : "text-zinc-400 hover:text-zinc-100"
              }`}
            >
              <FileText className="h-3.5 w-3.5" />
              Passages ({pageChunks.length})
            </button>
          </div>

          <div className="flex items-center gap-2">
            {/* Prev / Next PDF page */}
            <div className="flex items-center gap-0.5 rounded-md border border-zinc-800 bg-zinc-900/70 p-0.5">
              <button
                onClick={() => onNavigatePage(Math.max(MIN_PAGE, curPage - 1))}
                disabled={curPage <= MIN_PAGE}
                className="rounded p-1 text-zinc-400 transition hover:bg-zinc-800 hover:text-white disabled:opacity-30"
                title="Previous page (←)"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
              </button>
              <span className="px-1.5 font-mono text-[11px] text-zinc-300">
                {curPage}/{MAX_PAGE}
              </span>
              <button
                onClick={() => onNavigatePage(Math.min(MAX_PAGE, curPage + 1))}
                disabled={curPage >= MAX_PAGE}
                className="rounded p-1 text-zinc-400 transition hover:bg-zinc-800 hover:text-white disabled:opacity-30"
                title="Next page (→)"
              >
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>

            {tab === "page" && (
              <div className="flex items-center gap-0.5 rounded-md border border-zinc-800 bg-zinc-900/70 p-0.5">
                <button
                  onClick={() => setZoom((z) => Math.max(0.75, +(z - 0.25).toFixed(2)))}
                  className="rounded p-1 text-zinc-400 transition hover:bg-zinc-800 hover:text-white"
                  title="Zoom out"
                >
                  <ZoomOut className="h-3.5 w-3.5" />
                </button>
                <span className="w-10 text-center font-mono text-[11px] text-zinc-400">
                  {Math.round(zoom * 100)}%
                </span>
                <button
                  onClick={() => setZoom((z) => Math.min(2.25, +(z + 0.25).toFixed(2)))}
                  className="rounded p-1 text-zinc-400 transition hover:bg-zinc-800 hover:text-white"
                  title="Zoom in"
                >
                  <ZoomIn className="h-3.5 w-3.5" />
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Body — block overflow scroll so zooming never clips left/right edges */}
        <div className="flex-1 overflow-auto bg-[#0a0a0b] p-4">
          {tab === "page" ? (
            <div className="min-w-fit">
              <img
                src={`/pages/page_${curPage}.png`}
                alt={`KLH Document Printed Page ${curPage}`}
                style={{ width: `${Math.round(zoom * 100)}%` }}
                className="mx-auto block rounded-md border border-zinc-800 bg-white shadow-lg"
              />
            </div>
          ) : loading ? (
            <div className="py-10 text-center text-xs text-zinc-500">Loading page chunks…</div>
          ) : (
            <div className="space-y-3">
              {pageChunks.map((ch) => {
                const isPrimary = ch.chunk_id === citation.chunk_id;
                const isTable = ch.content_type === "table_image" || ch.content_type === "table_native";
                return (
                  <div
                    key={ch.chunk_id}
                    className={`rounded-lg border p-4 ${
                      isPrimary
                        ? "border-emerald-500/40 bg-[#111312]"
                        : isTable
                        ? "border-amber-500/25 bg-[#12110e]"
                        : "border-zinc-800 bg-[#111113]"
                    }`}
                  >
                    <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800/80 pb-2 text-[11px]">
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-zinc-300">{ch.chunk_id}</span>
                        {isPrimary && (
                          <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-400">
                            Cited
                          </span>
                        )}
                        {ch.content_type === "table_image" && (
                          <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-400">
                            OCR Table
                          </span>
                        )}
                        {ch.content_type === "table_native" && (
                          <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] font-medium text-zinc-300">
                            Native Table
                          </span>
                        )}
                      </div>
                      <span className="truncate text-zinc-500">
                        {ch.subsection || ch.section}
                      </span>
                    </div>
                    <div className="rag-prose">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {formatChunkForMarkdown(ch)}
                      </ReactMarkdown>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </aside>
    </>
  );
}
