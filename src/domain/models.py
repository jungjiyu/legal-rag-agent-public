from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RetrieveMode = Literal["hybrid", "dense", "sparse"]


class AgentRequest(BaseModel):
    query: str = Field(
        ...,
        description="The multiple-choice legal question to be analyzed and answered",
    )


class AgentResponse(BaseModel):
    answer: Literal["A", "B", "C", "D"] = Field(
        ...,
        description="The letter of the correct option",
    )


class EvidenceDoc(BaseModel):
    rank: int = Field(..., description="Rank in retrieved results")
    doc_id: str = Field(..., description="Internal document id")
    type: str = Field(..., description="Document type: statute, rule_card, concept, etc.")
    law: str | None = Field(default=None, description="Law name")
    article: str | None = Field(default=None, description="Article number or section")
    score: float = Field(..., description="Retriever score")
    text: str = Field(..., description="Retrieved document text")
    tags: list[str] = Field(default_factory=list, description="Document tags")
    source: str | None = Field(default=None, description="Original source")


class SearchDebugInfo(BaseModel):
    latency_ms: float = Field(..., description="Total search latency in milliseconds")
    retrieve_ms: float = Field(..., description="Retriever latency in milliseconds")
    top_k: int = Field(..., description="Requested top-k")
    mode: RetrieveMode = Field(..., description="Retriever mode")


class SearchResponse(BaseModel):
    query: str
    mode: RetrieveMode
    k: int
    docs: list[EvidenceDoc]
    debug: SearchDebugInfo | None = None


class QaRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language legal question")
    top_k: int = Field(default=6, ge=1, le=20, description="Number of retrieved docs")
    mode: RetrieveMode = Field(default="hybrid", description="Retriever mode")
    include_debug: bool = Field(default=True, description="Whether to include debug info")


class QaDebugInfo(BaseModel):
    latency_ms: float = Field(..., description="Total QA latency in milliseconds")
    retrieve_ms: float = Field(..., description="Retriever latency in milliseconds")
    llm_ms: float = Field(..., description="LLM generation latency in milliseconds")
    top_k: int = Field(..., description="Requested top-k")
    mode: RetrieveMode = Field(..., description="Retriever mode")
    repair: bool = Field(default=False, description="Whether output repair was used")
    context_wiped: bool = Field(default=False, description="Whether context was empty")
    law_anchor: str | None = Field(default=None, description="Dominant law in retrieved docs")
    overlap_top1: float | None = Field(default=None, description="Reserved for overlap score")
    intent: str | None = Field(default=None, description="Reserved for inferred intent")
    lookup: bool = Field(default=False, description="Whether query looks like statute lookup")


class QaResponse(BaseModel):
    query: str
    answer_text: str
    answer_sub: str | None = None
    tags: list[str] = Field(default_factory=list)
    docs: list[EvidenceDoc] = Field(default_factory=list)
    debug: QaDebugInfo | None = None