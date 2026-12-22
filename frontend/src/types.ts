export interface Citation {
  section: string;
  subsection?: string | null;
  printed_page: number;
  pdf_page: number;
  chunk_id: string;
  content_type: string;
  excerpt: string;
  verified: boolean;
  page_image_url: string;
}

export interface RetrievedChunk {
  chunk_id: string;
  section: string;
  subsection?: string | null;
  printed_page: number;
  pdf_page: number;
  content_type: string;
  text: string;
  bm25_score: number;
  vector_score: number;
  char_score: number;
  rrf_score: number;
  final_score: number;
  matched_subqueries: string[];
}

export interface DebugInfo {
  subqueries: string[];
  retrieved_chunks: RetrievedChunk[];
  top_hybrid_score: number;
  relevance_gate_passed: boolean;
  gate_reason: string;
  model_used: string;
  fallbacks_triggered: string[];
  citation_check_passed: boolean;
  removed_unverified_pages: number[];
  retrieval_ms: number;
  generation_ms: number;
  total_ms: number;
}

export interface ChatResponse {
  answer: string;
  status: "answered" | "partial" | "not_found";
  citations: Citation[];
  debug?: DebugInfo | null;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  status?: "answered" | "partial" | "not_found";
  citations?: Citation[];
  debug?: DebugInfo | null;
  isStreaming?: boolean;
  error?: string;
}

export interface DocumentStats {
  document_name: string;
  total_pdf_pages: number;
  printed_page_range: string;
  page_offset: string;
  total_chunks: number;
  chunks_by_type: Record<string, number>;
  sections: { section: string; pages: number[]; chunk_count: number }[];
  models_configured: string[];
  vision_models_configured: string[];
}
