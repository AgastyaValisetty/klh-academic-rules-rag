from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    chunk_id: str
    section: str
    subsection: Optional[str] = None
    printed_page: int
    pdf_page: int
    content_type: Literal["text", "table_native", "table_image", "faq", "heading_block"] = "text"
    parent_id: Optional[str] = None
    text: str
    char_count: int = 0
    token_estimate: int = 0


class RetrievedChunk(BaseModel):
    chunk_id: str
    section: str
    subsection: Optional[str] = None
    printed_page: int
    pdf_page: int
    content_type: str
    text: str
    bm25_score: float = 0.0
    vector_score: float = 0.0
    char_score: float = 0.0
    rrf_score: float = 0.0
    final_score: float = 0.0
    matched_subqueries: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    section: str
    subsection: Optional[str] = None
    printed_page: int
    pdf_page: int
    chunk_id: str
    content_type: str
    excerpt: str
    verified: bool = True
    page_image_url: str


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list)
    top_k: Optional[int] = Field(default=None, ge=1, le=12)
    include_debug: bool = True


class DebugInfo(BaseModel):
    subqueries: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    top_hybrid_score: float = 0.0
    relevance_gate_passed: bool = True
    gate_reason: str = ""
    model_used: str = "none"
    fallbacks_triggered: list[str] = Field(default_factory=list)
    citation_check_passed: bool = True
    removed_unverified_pages: list[int] = Field(default_factory=list)
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class ChatResponse(BaseModel):
    answer: str
    status: Literal["answered", "partial", "not_found"]
    citations: list[Citation] = Field(default_factory=list)
    follow_ups: list[str] = Field(default_factory=list)
    debug: Optional[DebugInfo] = None


class DocumentStats(BaseModel):
    document_name: str
    total_pdf_pages: int
    printed_page_range: str
    page_offset: str
    total_chunks: int
    chunks_by_type: dict[str, int]
    sections: list[dict[str, Any]]
    models_configured: list[str]
    vision_models_configured: list[str]
