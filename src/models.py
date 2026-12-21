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
    author_affiliations: dict[str, str] = field(default_factory=dict)
    oa_url: Optional[str] = None
    openalex_domain: Optional[str] = None
    openalex_field: Optional[str] = None
    openalex_type: Optional[str] = None
    high_volume_journal: bool = False

    def displayed_authors_with_affiliations(self) -> tuple[list[tuple[str, str]], int]:
        """Return ([(author_name, affiliation_or_empty), ...], total_author_count)."""
        if not self.authors:
            return [], 0
        limit = len(self.authors) if len(self.authors) <= 4 else 3
        items = [
            (name, self.author_affiliations.get(name, "").strip())
            for name in self.authors[:limit]
        ]
        return items, len(self.authors)

    @property
    def authors_display(self) -> str:
        items, total = self.displayed_authors_with_affiliations()
        if not items:
            return "Unknown authors"
        formatted = [
            f"{name} ({aff})" if aff else name
            for name, aff in items
        ]
        if total <= 4:
            return ", ".join(formatted)
        return f"{', '.join(formatted)} et al. ({total} authors)"


@dataclass
class ReviewedPaper:
    paper: Paper
    relevance_score: int
    matched_topics: list[str]
    methodologies: list[str]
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
    journals: list[Journal] = field(default_factory=list)
    mode: str = "gemini"  # "gemini" | "keyword_fallback" | "empty"
    model_used: Optional[str] = None
    fallback_reason: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
