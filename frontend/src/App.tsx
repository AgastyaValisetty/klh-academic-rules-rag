import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  ArrowUp,
  BookOpen,
  ShieldCheck,
  AlertTriangle,
  Ban,
  Trash2,
  Download,
  FileSearch,
  Loader2,
  PanelLeftClose,
  PanelLeftOpen,
  Copy,
  Check,
  Search,
  Activity,
  RotateCcw,
} from "lucide-react";
import { fetchDocumentStats, streamChat } from "./lib/api";
import { PRESET_QUERIES } from "./lib/queries";
import { EvidenceDrawer } from "./components/EvidenceDrawer";
import { RagInspector } from "./components/RagInspector";
import { BenchmarkModal } from "./components/BenchmarkModal";
import type { Citation, DocumentStats, Message } from "./types";

function StatusBadge({ status }: { status?: "answered" | "partial" | "not_found" }) {
  if (!status) return null;
  if (status === "answered") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 px-2 py-0.5 text-[11px] font-medium text-emerald-400 ring-1 ring-emerald-500/25">
        <ShieldCheck className="h-3 w-3" />
        Grounded
      </span>
    );
  }
  if (status === "partial") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/10 px-2 py-0.5 text-[11px] font-medium text-amber-400 ring-1 ring-amber-500/25">
        <AlertTriangle className="h-3 w-3" />
        Partial
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-red-500/10 px-2 py-0.5 text-[11px] font-medium text-red-400 ring-1 ring-red-500/25">
      <Ban className="h-3 w-3" />
      Not in document
    </span>
  );
}

/** Turn inline citations like `[Grading Process · p.16]` into clickable cite links! */
function linkifyInlineCitations(markdown: string): string {
  return markdown.replace(
    /\[([^\]\n]+?(?:·|,)\s*p\.?\s*(\d{1,2}))\](?!\()/gi,
    (_full, label: string, page: string) => `[${label.trim()}](#cite-p${page})`
  );
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [stats, setStats] = useState<DocumentStats | null>(null);
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [sectionSearch, setSectionSearch] = useState("");
  const [benchmarkOpen, setBenchmarkOpen] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [streamMeta, setStreamMeta] = useState<string>("");

  const scrollRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    fetchDocumentStats()
      .then(setStats)
      .catch((err) => console.error("Failed to fetch stats:", err));
  }, []);

  // Only scroll to bottom during active conversation — NEVER clip the hero on initial empty state!
  useEffect(() => {
    if (!scrollRef.current) return;
    if (messages.length === 0) {
      scrollRef.current.scrollTop = 0;
    } else {
      scrollRef.current.scrollTo({
        top: scrollRef.current.scrollHeight,
        behavior: "smooth",
      });
    }
  }, [messages.length, loading]);

  // Press `/` anywhere to focus the composer
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "/" && !benchmarkOpen && !activeCitation) {
        const tag = (e.target as HTMLElement | null)?.tagName;
        if (tag !== "INPUT" && tag !== "TEXTAREA") {
          e.preventDefault();
          inputRef.current?.focus();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [benchmarkOpen, activeCitation]);

  const filteredSections = useMemo(() => {
    const list = stats?.sections ?? [];
    const q = sectionSearch.trim().toLowerCase();
    if (!q) return list;
    return list.filter(
      (s) =>
        s.section.toLowerCase().includes(q) ||
        s.pages.some((p) => `p.${p}`.includes(q) || String(p) === q)
    );
  }, [stats, sectionSearch]);

  const askQuestion = async (rawQuery: string) => {
    const q = rawQuery.trim();
    if (!q || loading) return;

    const userMsg: Message = { id: `u_${Date.now()}`, role: "user", content: q };
    const assistantId = `a_${Date.now() + 1}`;
    const placeholder: Message = {
      id: assistantId,
      role: "assistant",
      content: "",
      isStreaming: true,
    };

    const history = messages
      .filter((m) => !m.isStreaming && m.content)
      .slice(-4)
      .map((m) => ({ role: m.role, content: m.content }));

    setMessages((prev) => [...prev, userMsg, placeholder]);
    setInput("");
    setLoading(true);
    setStreamMeta("Searching index…");

    const ctrl = new AbortController();
    abortRef.current = ctrl;

    try {
      await streamChat(
        q,
        history,
        (delta) => {
          setMessages((prev) =>
            prev.map((m) => (m.id === assistantId ? { ...m, content: m.content + delta } : m))
          );
        },
        (meta) => {
          setStreamMeta(
            `p.[${meta.candidate_pages.join(", ")}] · ${Math.round(meta.retrieval_ms)}ms`
          );
        },
        (finalResp) => {
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantId
                ? {
                    ...m,
                    content: finalResp.answer,
                    status: finalResp.status,
                    citations: finalResp.citations,
                    follow_ups: finalResp.follow_ups,
                    debug: finalResp.debug,
                    isStreaming: false,
                  }
                : m
            )
          );
        },
        ctrl.signal
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Request failed";
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? {
                ...m,
                content: `Unable to reach the RAG backend: ${msg}`,
                isStreaming: false,
                error: msg,
              }
            : m
        )
      );
    } finally {
      setLoading(false);
      setStreamMeta("");
      abortRef.current = null;
    }
  };

  const copyMessage = (id: string, text: string) => {
    navigator.clipboard.writeText(text).catch(() => {});
    setCopiedId(id);
    setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1500);
  };

  const exportMarkdown = () => {
    const lines = ["# KLH Academic Rules Assistant — Export\n"];
    for (const m of messages) {
      lines.push(
        m.role === "user"
          ? `### Student\n${m.content}\n`
          : `### Assistant (${m.status ?? "answer"})\n${m.content}\n`
      );
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "klh-rag-session.md";
    a.click();
    URL.revokeObjectURL(url);
  };

  const openPageDirect = (page: number, section = "KLH Regulations") => {
    setActiveCitation({
      section,
      printed_page: page,
      pdf_page: page - 1,
      chunk_id: `page-only-${page}`,
      content_type: "page",
      excerpt: `Direct view of KLH_Document.pdf printed page ${page}.`,
      verified: true,
      page_image_url: `/pages/page_${page}.png`,
    });
  };

  const openInlineCitation = (page: number, messageCitations?: Citation[], label?: string) => {
    const exact = messageCitations?.find((c) => c.printed_page === page);
    if (exact) setActiveCitation(exact);
    else openPageDirect(page, label?.replace(/·\s*p\.?\s*\d+/i, "").trim() || "KLH Regulations");
  };

  return (
    <div className="flex h-screen overflow-hidden bg-[#0a0a0b] text-zinc-100">
      {/* Minimal Sidebar */}
      {sidebarOpen && (
        <aside className="flex w-64 shrink-0 flex-col border-r border-zinc-800/80 bg-[#0d0d0f]">
          <div className="flex items-center justify-between border-b border-zinc-800/80 px-4 py-3.5">
            <div className="flex items-center gap-2.5">
              <div className="flex h-7 w-7 items-center justify-center rounded-md bg-zinc-100 text-zinc-950">
                <span className="text-xs font-bold tracking-tight">KL</span>
              </div>
              <div className="leading-tight">
                <div className="flex items-center gap-1.5">
                  <span className="text-sm font-semibold tracking-tight text-zinc-100">
                    Rules AI
                  </span>
                  <span className="h-1.5 w-1.5 rounded-full bg-red-500" title="KLH Y25" />
                </div>
                <p className="text-[10px] text-zinc-500">Y25 B.Tech. AI & DS</p>
              </div>
            </div>
            <button
              onClick={() => setSidebarOpen(false)}
              className="rounded-md p-1 text-zinc-500 transition hover:bg-zinc-900 hover:text-zinc-200"
              title="Hide sidebar"
            >
              <PanelLeftClose className="h-4 w-4" />
            </button>
          </div>

          {/* Index Summary */}
          <div className="border-b border-zinc-800/80 px-4 py-3">
            <div className="flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-wider text-zinc-500">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
              Index Ready
            </div>
            <p className="mt-1 truncate text-xs text-zinc-300">
              {stats?.document_name ?? "Problem 1 KLH_Document.pdf"}
            </p>
            <div className="mt-2.5 grid grid-cols-2 gap-2">
              <div className="rounded-md border border-zinc-800 bg-[#111113] px-2.5 py-1.5">
                <div className="font-mono text-sm font-medium text-zinc-100">
                  {stats?.total_pdf_pages ?? 28}
                </div>
                <div className="text-[10px] text-zinc-500">
                  pp. {stats?.printed_page_range ?? "2–29"}
                </div>
              </div>
              <div className="rounded-md border border-zinc-800 bg-[#111113] px-2.5 py-1.5">
                <div className="font-mono text-sm font-medium text-zinc-100">
                  {stats?.total_chunks ?? 118}
                </div>
                <div className="text-[10px] text-zinc-500">chunks</div>
              </div>
            </div>
            {stats?.chunks_by_type && (
              <div className="mt-2 flex flex-wrap gap-1">
                {Object.entries(stats.chunks_by_type).map(([k, v]) => (
                  <span
                    key={k}
                    className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                      k === "table_image"
                        ? "bg-amber-500/10 text-amber-400 ring-1 ring-amber-500/20"
                        : "bg-zinc-900 text-zinc-500 ring-1 ring-zinc-800/80"
                    }`}
                  >
                    {k}:{v}
                  </span>
                ))}
              </div>
            )}
          </div>

          {/* Search + Section Explorer */}
          <div className="flex flex-1 flex-col overflow-hidden px-2.5 py-3">
            <div className="relative mb-2 px-1">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-zinc-500" />
              <input
                type="text"
                value={sectionSearch}
                onChange={(e) => setSectionSearch(e.target.value)}
                placeholder="Filter sections or page…"
                className="w-full rounded-md border border-zinc-800 bg-[#111113] py-1.5 pl-8 pr-2.5 text-xs text-zinc-200 placeholder-zinc-500 outline-none focus:border-zinc-600"
              />
            </div>
            <div className="flex-1 space-y-0.5 overflow-y-auto pb-3">
              {filteredSections.map((sec) => (
                <button
                  key={sec.section}
                  onClick={() => openPageDirect(sec.pages[0], sec.section)}
                  className="flex w-full items-center justify-between rounded-md px-2 py-1.5 text-left text-xs text-zinc-400 transition hover:bg-zinc-900 hover:text-zinc-100"
                >
                  <span className="truncate pr-2">{sec.section}</span>
                  <span className="shrink-0 font-mono text-[10px] text-zinc-600">
                    p.{sec.pages[0]}
                  </span>
                </button>
              ))}
              {filteredSections.length === 0 && (
                <p className="px-2 py-4 text-center text-[11px] text-zinc-500">
                  No sections match "{sectionSearch}"
                </p>
              )}
            </div>
          </div>

          {/* Footer */}
          <div className="border-t border-zinc-800/80 px-4 py-3 text-[10px] text-zinc-500">
            <p className="truncate font-mono text-zinc-400">
              {stats?.models_configured?.[0]?.replace(":free", "") ?? "openrouter:free"}
            </p>
            <p className="mt-0.5">BM25 · TF-IDF · RRF · OCR</p>
          </div>
        </aside>
      )}

      {/* Main Content */}
      <main className="flex min-w-0 flex-1 flex-col">
        {/* Top bar */}
        <header className="flex items-center justify-between gap-2 border-b border-zinc-800/80 bg-[#0a0a0b]/95 px-4 py-3 backdrop-blur sm:px-5">
          <div className="flex min-w-0 items-center gap-2.5">
            {!sidebarOpen && (
              <button
                onClick={() => setSidebarOpen(true)}
                className="shrink-0 rounded-md p-1.5 text-zinc-400 transition hover:bg-zinc-900 hover:text-zinc-100"
                title="Show sidebar"
              >
                <PanelLeftOpen className="h-4 w-4" />
              </button>
            )}
            <div className="flex min-w-0 items-center gap-2">
              <h2 className="truncate whitespace-nowrap text-sm font-medium tracking-tight text-zinc-100">
                Academic Rules Assistant
              </h2>
              <span className="hidden shrink-0 rounded-full border border-zinc-800 bg-zinc-900 px-2 py-0.5 font-mono text-[10px] text-zinc-400 lg:inline">
                KLH_Document.pdf
              </span>
            </div>
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            <button
              onClick={() => setBenchmarkOpen(true)}
              className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md border border-zinc-800 bg-[#111113] px-2.5 py-1.5 text-xs text-zinc-200 transition hover:border-emerald-500/40 hover:text-emerald-300"
              title="Run live 18-query retrieval & gate benchmark"
            >
              <Activity className="h-3.5 w-3.5 text-emerald-400" />
              Benchmark
            </button>
            {messages.length > 0 && (
              <>
                <button
                  onClick={exportMarkdown}
                  className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md border border-zinc-800 bg-[#111113] px-2.5 py-1.5 text-xs text-zinc-300 transition hover:border-zinc-700 hover:text-white"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">Export</span>
                </button>
                <button
                  onClick={() => {
                    abortRef.current?.abort();
                    setMessages([]);
                    setActiveCitation(null);
                  }}
                  className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md border border-zinc-800 bg-[#111113] px-2.5 py-1.5 text-xs text-zinc-400 transition hover:border-red-500/30 hover:text-red-400"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  <span className="hidden sm:inline">Clear</span>
                </button>
              </>
            )}
          </div>
        </header>

        {/* Scrollable Chat / Empty State Area */}
        <div ref={scrollRef} className="flex-1 overflow-y-auto px-4 py-6 sm:px-8">
          <div className="mx-auto max-w-3xl space-y-6">
            {messages.length === 0 ? (
              <div className="pb-6 pt-3">
                <div className="max-w-xl">
                  <div className="mb-3 inline-flex items-center gap-2 rounded-full border border-zinc-800 bg-[#111113] px-3 py-1 text-[11px] text-zinc-400">
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                    Closed-book RAG · Verified page citations
                  </div>
                  <h2 className="text-2xl font-semibold tracking-tight text-zinc-50 sm:text-3xl">
                    Ask anything about KLH Y25 academic regulations.
                  </h2>
                  <p className="mt-2 text-sm leading-relaxed text-zinc-400">
                    Answers come strictly from{" "}
                    <span className="text-zinc-200">KLH_Document.pdf</span> (pp. 2–29) — including
                    recovered grading tables on p.16 — with inline clickable citations and PDF previews.
                  </p>
                </div>

                {/* Preset Queries (no aggressive line clamping) */}
                <div className="mt-7">
                  <div className="mb-2.5 flex items-center justify-between">
                    <p className="text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                      10 Official Test Queries
                    </p>
                    <button
                      onClick={() => setBenchmarkOpen(true)}
                      className="font-mono text-[11px] text-emerald-400 hover:underline"
                    >
                      Verify all live →
                    </button>
                  </div>
                  <div className="grid gap-2 sm:grid-cols-2">
                    {PRESET_QUERIES.filter((p) => p.tag === "handout").map((p) => (
                      <button
                        key={p.id}
                        onClick={() => askQuestion(p.query)}
                        className="group flex flex-col items-start rounded-lg border border-zinc-800/90 bg-[#111113] px-3.5 py-2.5 text-left transition hover:border-zinc-600 hover:bg-[#161618]"
                      >
                        <div className="flex w-full items-center justify-between">
                          <span className="font-mono text-[10px] font-medium text-zinc-500 group-hover:text-zinc-200">
                            {p.id}
                          </span>
                          <span className="text-[11px] font-medium text-zinc-300 group-hover:text-white">
                            {p.label}
                          </span>
                        </div>
                        <p className="mt-1 text-xs leading-relaxed text-zinc-500 group-hover:text-zinc-300">
                          {p.query}
                        </p>
                      </button>
                    ))}
                  </div>
                </div>

                {/* Out-of-scope traps */}
                <div className="mt-5">
                  <p className="mb-2 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                    Out-of-Scope Tests
                  </p>
                  <div className="flex flex-wrap gap-2">
                    {PRESET_QUERIES.filter((p) => p.tag === "oos").map((p) => (
                      <button
                        key={p.id}
                        onClick={() => askQuestion(p.query)}
                        className="inline-flex items-center gap-1.5 rounded-full border border-zinc-800 bg-[#111113] px-3 py-1.5 text-xs text-zinc-400 transition hover:border-red-500/40 hover:text-red-300"
                      >
                        <span className="h-1.5 w-1.5 rounded-full bg-red-500/80" />
                        {p.query}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              messages.map((m, mIdx) => (
                <div
                  key={m.id}
                  className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}
                >
                  {m.role === "user" ? (
                    <div className="max-w-xl rounded-2xl rounded-br-sm border border-zinc-700/70 bg-zinc-800/90 px-4 py-2.5 text-sm leading-relaxed text-zinc-100">
                      {m.content}
                    </div>
                  ) : (
                    <div className="w-full rounded-xl border border-zinc-800/90 bg-[#111113] p-5">
                      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-xs font-medium text-zinc-200">Rules AI</span>
                          <StatusBadge status={m.status} />
                          {m.isStreaming && (
                            <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-zinc-500">
                              <Loader2 className="h-3 w-3 animate-spin" />
                              {streamMeta || "thinking"}
                            </span>
                          )}
                        </div>
                        {!m.isStreaming && m.content && (
                          <div className="flex items-center gap-1">
                            {m.error && mIdx > 0 && (
                              <button
                                onClick={() => askQuestion(messages[mIdx - 1].content)}
                                className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] text-zinc-400 transition hover:bg-zinc-900 hover:text-zinc-100"
                              >
                                <RotateCcw className="h-3 w-3" />
                                Retry
                              </button>
                            )}
                            <button
                              onClick={() => copyMessage(m.id, m.content)}
                              className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] text-zinc-500 transition hover:bg-zinc-900 hover:text-zinc-200"
                              title="Copy answer"
                            >
                              {copiedId === m.id ? (
                                <>
                                  <Check className="h-3 w-3 text-emerald-400" />
                                  Copied
                                </>
                              ) : (
                                <>
                                  <Copy className="h-3 w-3" />
                                  Copy
                                </>
                              )}
                            </button>
                          </div>
                        )}
                      </div>

                      {m.content ? (
                        <div className="rag-prose">
                          <ReactMarkdown
                            remarkPlugins={[remarkGfm]}
                            components={{
                              a: ({ href, children }) => {
                                if (href && href.startsWith("#cite-p")) {
                                  const pg = parseInt(href.replace("#cite-p", ""), 10);
                                  return (
                                    <button
                                      type="button"
                                      onClick={() =>
                                        openInlineCitation(pg, m.citations, String(children))
                                      }
                                      className="mx-0.5 inline-flex items-center gap-1 rounded border border-zinc-700/80 bg-zinc-900 px-1.5 py-0.5 align-baseline font-mono text-[11px] font-medium text-emerald-400 transition hover:border-emerald-500/60 hover:bg-zinc-800 hover:text-emerald-300"
                                      title={`Inspect KLH_Document.pdf printed page ${pg}`}
                                    >
                                      {children}
                                    </button>
                                  );
                                }
                                return (
                                  <a
                                    href={href}
                                    target="_blank"
                                    rel="noreferrer"
                                    className="text-zinc-200 underline decoration-zinc-600 hover:text-white"
                                  >
                                    {children}
                                  </a>
                                );
                              },
                            }}
                          >
                            {linkifyInlineCitations(m.content)}
                          </ReactMarkdown>
                        </div>
                      ) : (
                        <div className="flex items-center gap-2 py-2 text-xs text-zinc-500">
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          Retrieving passages…
                        </div>
                      )}

                      {/* Clickable Source Pills */}
                      {m.citations && m.citations.length > 0 && (
                        <div className="mt-4 border-t border-zinc-800/80 pt-3">
                          <p className="mb-2 flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-wider text-zinc-500">
                            <FileSearch className="h-3 w-3" />
                            Verified Sources (click to open PDF)
                          </p>
                          <div className="flex flex-wrap gap-1.5">
                            {m.citations.map((c, idx) => (
                              <button
                                key={`${c.chunk_id}-${idx}`}
                                onClick={() => setActiveCitation(c)}
                                className="inline-flex items-center gap-1.5 rounded-md border border-zinc-800 bg-[#0d0d0f] px-2.5 py-1 text-xs text-zinc-300 transition hover:border-zinc-600 hover:text-white"
                              >
                                <BookOpen className="h-3 w-3 text-zinc-500" />
                                <span>{c.subsection || c.section}</span>
                                <span className="font-mono text-[10px] text-emerald-400">
                                  p.{c.printed_page}
                                </span>
                                {c.content_type === "table_image" && (
                                  <span className="rounded bg-amber-500/15 px-1 text-[10px] text-amber-400">
                                    ocr
                                  </span>
                                )}
                              </button>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Contextual Follow-up Chips */}
                      {!m.isStreaming && m.follow_ups && m.follow_ups.length > 0 && (
                        <div className="mt-3.5 flex flex-wrap gap-1.5">
                          {m.follow_ups.map((fq) => (
                            <button
                              key={fq}
                              onClick={() => askQuestion(fq)}
                              className="rounded-full border border-zinc-800 bg-[#0d0d0f] px-2.5 py-1 text-[11px] text-zinc-400 transition hover:border-zinc-600 hover:text-zinc-100"
                            >
                              {fq}
                            </button>
                          ))}
                        </div>
                      )}

                      {m.debug && (
                        <RagInspector
                          debug={m.debug}
                          onInspectChunk={(c) => setActiveCitation(c)}
                        />
                      )}
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        </div>

        {/* Composer */}
        <div className="border-t border-zinc-800/80 bg-[#0a0a0b] px-4 py-3.5 sm:px-8">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              askQuestion(input);
            }}
            className="mx-auto flex max-w-3xl items-end gap-2 rounded-xl border border-zinc-800 bg-[#111113] p-1.5 transition focus-within:border-zinc-600"
          >
            <textarea
              ref={inputRef}
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  askQuestion(input);
                }
              }}
              placeholder="Ask a question… (press / to focus)"
              className="min-h-[40px] w-full resize-none bg-transparent px-3 py-2.5 text-sm leading-snug text-zinc-100 placeholder-zinc-500 outline-none"
            />
            <button
              type="submit"
              disabled={loading || !input.trim()}
              className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-zinc-100 text-zinc-950 transition hover:bg-white disabled:cursor-not-allowed disabled:bg-zinc-800 disabled:text-zinc-500"
              title="Send"
            >
              {loading ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <ArrowUp className="h-4 w-4" />
              )}
            </button>
          </form>
        </div>
      </main>

      <EvidenceDrawer
        citation={activeCitation}
        onClose={() => setActiveCitation(null)}
        onNavigatePage={(pg) => openPageDirect(pg, activeCitation?.section || "KLH Regulations")}
      />
      <BenchmarkModal
        open={benchmarkOpen}
        onClose={() => setBenchmarkOpen(false)}
        onAskLive={(q) => askQuestion(q)}
      />
    </div>
  );
}
