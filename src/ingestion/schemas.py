from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DocType = Literal["statute", "rule_card", "concept"]


class CorpusDoc(BaseModel):
    doc_id: str = Field(..., description="Stable unique id, e.g. rulecard:000123")
    type: DocType
    text: str

    # metadata
    law: str | None = None  # "형법" / "형사소송법" / None
    article: str | None = None  # e.g. "제10조"
    tags: list[str] = Field(default_factory=list)
    source: str | None = None  # file path or dataset name
    created_at: str | None = None  # ISO string
    version: str = "v1"
