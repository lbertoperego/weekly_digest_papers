from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Journal:
    discipline: str
    name: str
    short_name: str
    issns: list[str]
    high_volume: bool = False


@dataclass
class Paper:
    doi: str
    title: str
    authors: list[str]
    journal_name: str
    journal_short_name: str
    discipline: str
    published_date: str
    url: str
    abstract: str = ""
    is_advance: bool = False
    oa_url: Optional[str] = None
    openalex_domain: Optional[str] = None
    openalex_field: Optional[str] = None
    high_volume_journal: bool = False

    @property
    def authors_display(self) -> str:
        if not self.authors:
            return "Unknown authors"
        if len(self.authors) <= 4:
            return ", ".join(self.authors)
        return f"{', '.join(self.authors[:3])} et al. ({len(self.authors)} authors)"


@dataclass
class ReviewedPaper:
    paper: Paper
    relevance_score: int
    matched_topics: list[str]
    summary: str
    why_it_matters: str


@dataclass
class DigestResult:
    run_date: str
    lookback_days: int
    total_journals: int
    total_fetched: int
    total_new_candidates: int
    selected_papers: list[ReviewedPaper] = field(default_factory=list)
    highlights: list[str] = field(default_factory=list)
    mode: str = "gemini"  # "gemini" | "keyword_fallback" | "empty"
    model_used: Optional[str] = None
    fallback_reason: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
