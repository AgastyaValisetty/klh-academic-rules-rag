import type { ChatResponse, DocumentStats } from "../types";

export async function fetchDocumentStats(): Promise<DocumentStats> {
  const res = await fetch("/api/document/stats");
  if (!res.ok) throw new Error(`Stats failed: HTTP ${res.status}`);
  return res.json();
}

export async function fetchChunk(chunkId: string): Promise<{ text: string; section: string; subsection?: string; printed_page: number; pdf_page: number; content_type: string }> {
  const res = await fetch(`/api/chunks/${encodeURIComponent(chunkId)}`);
  if (!res.ok) throw new Error(`Chunk fetch failed: HTTP ${res.status}`);
  return res.json();
}

export async function streamChat(
  question: string,
  history: { role: "user" | "assistant"; content: string }[],
  onDelta: (text: string) => void,
  onMeta: (meta: { subqueries: string[]; retrieval_ms: number; candidate_pages: number[] }) => void,
  onDone: (resp: ChatResponse) => void,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history, include_debug: true }),
    signal,
  });

  if (!res.ok || !res.body) {
    // Fallback to non-streaming endpoint
    const fb = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, history, include_debug: true }),
      signal,
    });
    if (!fb.ok) {
      const txt = await fb.text();
      throw new Error(txt || `HTTP ${fb.status}`);
    }
    const data: ChatResponse = await fb.json();
    onDelta(data.answer);
    onDone(data);
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";

    for (const block of blocks) {
      let eventName = "message";
      let dataStr = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
      }
      if (!dataStr) continue;
      try {
        const parsed = JSON.parse(dataStr);
        if (eventName === "delta" && parsed.text) onDelta(parsed.text);
        else if (eventName === "meta") onMeta(parsed);
        else if (eventName === "done") onDone(parsed as ChatResponse);
      } catch {
        // ignore malformed chunk
      }
    }
  }
}
