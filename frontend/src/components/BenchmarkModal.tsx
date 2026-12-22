import { useEffect, useState } from "react";
import { X, Play, CheckCircle2, XCircle, Loader2, Activity, ArrowUpRight } from "lucide-react";
import { fetchBenchmark } from "../lib/api";
import type { BenchmarkResponse } from "../types";

interface Props {
  open: boolean;
  onClose: () => void;
  onAskLive: (question: string) => void;
}

export function BenchmarkModal({ open, onClose, onAskLive }: Props) {
  const [data, setData] = useState<BenchmarkResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [filter, setFilter] = useState<"all" | "handout" | "unseen" | "out_of_scope">("all");
  const [error, setError] = useState<string | null>(null);

  const run = () => {
    setLoading(true);
    setError(null);
    fetchBenchmark()
      .then(setData)
      .catch((e) => setError(e instanceof Error ? e.message : "Benchmark failed"))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    if (open && !data && !loading) run();
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const rows = (data?.results ?? []).filter((r) => filter === "all" || r.category === filter);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
      <div className="flex max-h-[86vh] w-full max-w-4xl flex-col overflow-hidden rounded-xl border border-zinc-800 bg-[#0d0d0f] shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <Activity className="h-4 w-4 text-emerald-400" />
            <div>
              <h3 className="text-sm font-semibold tracking-tight text-zinc-100">
                Live Retrieval & Gate Benchmark
              </h3>
              <p className="text-[11px] text-zinc-500">
                Executes all 18 evaluation queries directly against the live HybridRetriever (zero hardcoded outputs)
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={run}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-md border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs font-medium text-zinc-100 transition hover:bg-zinc-800 disabled:opacity-50"
            >
              {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              Re-run
            </button>
            <button
              onClick={onClose}
              className="rounded-md p-1.5 text-zinc-500 transition hover:bg-zinc-900 hover:text-zinc-100"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Summary KPIs */}
        {data && (
          <div className="grid grid-cols-2 gap-2.5 border-b border-zinc-800/80 px-5 py-3.5 sm:grid-cols-4">
            <div className="rounded-lg border border-zinc-800 bg-[#111113] p-3">
              <div className="text-[10px] font-medium uppercase tracking-wider text-zinc-500">Handout Hit@K</div>
              <div className="mt-1 font-mono text-xl font-semibold text-emerald-400">
                {data.summary.handout_passed}/{data.summary.handout_total}
              </div>
            </div>
            <div className="rounded-lg border border-zinc-800 bg-[#111113] p-3">
              <div className="text-[10px] font-medium uppercase tracking-wider text-zinc-500">Unseen Hit@K</div>
              <div className="mt-1 font-mono text-xl font-semibold text-zinc-100">
                {data.summary.unseen_passed}/{data.summary.unseen_total}
              </div>
            </div>
            <div className="rounded-lg border border-zinc-800 bg-[#111113] p-3">
              <div className="text-[10px] font-medium uppercase tracking-wider text-zinc-500">OOS Gate Blocked</div>
              <div className="mt-1 font-mono text-xl font-semibold text-red-400">
                {data.summary.oos_blocked}/{data.summary.oos_total}
              </div>
            </div>
            <div className="rounded-lg border border-zinc-800 bg-[#111113] p-3">
              <div className="text-[10px] font-medium uppercase tracking-wider text-zinc-500">Total Runtime</div>
              <div className="mt-1 font-mono text-xl font-semibold text-zinc-100">
                {Math.round(data.total_ms)}ms
              </div>
            </div>
          </div>
        )}

        {/* Filter Tabs */}
        <div className="flex items-center gap-1 border-b border-zinc-800/80 px-5 py-2">
          {(["all", "handout", "unseen", "out_of_scope"] as const).map((tab) => (
            <button
              key={tab}
              onClick={() => setFilter(tab)}
              className={`rounded-md px-2.5 py-1 text-xs font-medium capitalize transition ${
                filter === tab
                  ? "bg-zinc-100 text-zinc-950"
                  : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-100"
              }`}
            >
              {tab.replace(/_/g, " ")}
            </button>
          ))}
        </div>

        {/* Table Body */}
        <div className="flex-1 overflow-auto px-5 py-3">
          {loading && !data ? (
            <div className="flex items-center justify-center gap-2 py-12 text-xs text-zinc-400">
              <Loader2 className="h-4 w-4 animate-spin" />
              Running live retrieval benchmark…
            </div>
          ) : error ? (
            <div className="rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-300">
              {error}
            </div>
          ) : (
            <div className="divide-y divide-zinc-800/70">
              {rows.map((r) => (
                <div
                  key={r.id}
                  className="flex flex-col gap-2 py-3 sm:flex-row sm:items-center sm:justify-between"
                >
                  <div className="min-w-0 flex-1 pr-3">
                    <div className="flex flex-wrap items-center gap-2">
                      {r.passed ? (
                        <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                      ) : (
                        <XCircle className="h-3.5 w-3.5 shrink-0 text-red-400" />
                      )}
                      <span className="font-mono text-xs font-semibold text-zinc-200">{r.id}</span>
                      <span className="rounded bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400 ring-1 ring-zinc-800">
                        {r.category}
                      </span>
                      <span className="font-mono text-[10px] text-zinc-500">
                        {r.latency_ms}ms · {r.subquery_count} sq
                      </span>
                      {r.category === "out_of_scope" ? (
                        <span className="font-mono text-[10px] text-red-400">
                          gate={r.gate_passed ? "OPEN" : "BLOCKED"}
                        </span>
                      ) : (
                        <span className="font-mono text-[10px] text-emerald-400">
                          exp {JSON.stringify(r.expected_pages)} · ret {JSON.stringify(r.retrieved_pages)}
                        </span>
                      )}
                    </div>
                    <p className="mt-1 text-xs text-zinc-300">{r.question}</p>
                    {r.top_sections.length > 0 && r.category !== "out_of_scope" && (
                      <p className="mt-0.5 truncate font-mono text-[10px] text-zinc-500">
                        Top: {r.top_sections.join(" · ")}
                      </p>
                    )}
                  </div>
                  <button
                    onClick={() => {
                      onClose();
                      onAskLive(r.question);
                    }}
                    className="inline-flex shrink-0 items-center gap-1 rounded-md border border-zinc-800 bg-[#111113] px-2.5 py-1.5 text-[11px] font-medium text-zinc-300 transition hover:border-zinc-600 hover:text-white"
                  >
                    Ask live
                    <ArrowUpRight className="h-3 w-3" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
