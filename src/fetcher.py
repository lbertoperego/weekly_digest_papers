from __future__ import annotations

import html
import logging
import os
import re
import time
from datetime import date, timedelta
from typing import Any, Optional

import requests

from .models import Journal, Paper
from .state import normalize_doi

logger = logging.getLogger(__name__)

CROSSREF_WORKS_URL = "https://api.crossref.org/works"
OPENALEX_WORKS_URL = "https://api.openalex.org/works"

# Broad stems used ONLY to keep potentially relevant papers from high-volume
# general science journals (Nature, Science, PNAS) when OpenAlex classifies them
# under a natural-science domain.
HIGH_VOLUME_KEEP_FIELDS = {
    "Social Sciences",
    "Computer Science",
    "Decision Sciences",
    "Business, Management and Accounting",
    "Economics, Econometrics and Finance",
    "Psychology",
}

# Unambiguous governance/social-science stems that override a natural-science
# OpenAlex classification in high-volume journals (Nature, Science, PNAS).
HIGH_VOLUME_STRICT_STEMS = (
    "bureaucr",
    "corrupt",
    "briber",
    "administrative capacity",
    "state capacity",
    "patronage",
    "politiciz",
    "clientelis",
    "meritocra",
    "civil serv",
    "public sector",
    "public administration",
    "public policy",
    "government reform",
    "performance management",
    "goodhart",
)


def clean_title(raw: str) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    text = re.sub(
        r"</?(?:i|em|b|strong|sup|sub|u|scp|jats:italic|jats:bold|jats:sup|jats:sub)\b[^>]*>",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_abstract(raw: str) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    # Remove inline formatting tags without introducing spaces around punctuation.
    text = re.sub(
        r"</?(?:i|em|b|strong|sup|sub|u|jats:italic|jats:bold|jats:sup|jats:sub)\b[^>]*>",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^abstract\s*[:.\-]?\s*", "", text, flags=re.IGNORECASE)
    return text.strip()


def reconstruct_openalex_abstract(inverted_index: Optional[dict[str, list[int]]]) -> str:
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        if not isinstance(idxs, list):
            continue
        for idx in idxs:
            if isinstance(idx, int):
                positions.append((idx, word))
    if not positions:
        return ""
    positions.sort(key=lambda item: item[0])
    return clean_abstract(" ".join(word for _, word in positions))


def parse_crossref_date(date_obj: Optional[dict[str, Any]]) -> Optional[date]:
    if not date_obj or not isinstance(date_obj, dict):
        return None
    parts = date_obj.get("date-parts")
    if not parts or not isinstance(parts, list) or not parts[0]:
        return None
    ymd = parts[0]
    try:
        year = int(ymd[0])
        month = int(ymd[1]) if len(ymd) > 1 and ymd[1] else 1
        day = int(ymd[2]) if len(ymd) > 2 and ymd[2] else 1
        return date(year, month, day)
    except (ValueError, TypeError):
        return None


def extract_authors(raw_authors: Optional[list[dict[str, Any]]]) -> list[str]:
    if not raw_authors:
        return []
    names: list[str] = []
    for author in raw_authors:
        if not isinstance(author, dict):
            continue
        given = (author.get("given") or "").strip()
        family = (author.get("family") or "").strip()
        name = (author.get("name") or "").strip()
        if given and family:
            names.append(f"{given} {family}")
        elif family:
            names.append(family)
        elif name:
            names.append(name)
    return names


def is_excluded_title(title: str, compiled_patterns: list[re.Pattern[str]]) -> bool:
    stripped = title.strip()
    if not stripped:
        return True
    return any(pattern.search(stripped) for pattern in compiled_patterns)


def is_advance_article(item: dict[str, Any]) -> bool:
    """Detect Advance Articles / OnlineFirst / Early View publications.

    Publishers mint DOIs with `published-online` (or `created`) before assigning
    the paper to a paginated print issue.
    """
    has_issue = bool(item.get("issue"))
    has_print = parse_crossref_date(item.get("published-print")) is not None
    has_online = parse_crossref_date(item.get("published-online")) is not None
    if has_online and not has_issue and not has_print:
        return True
    if not has_issue and not has_print and not item.get("page"):
        return True
    return False


def build_session(contact_email: str) -> requests.Session:
    session = requests.Session()
    ua = "weekly-journal-digest/1.0"
    if contact_email:
        ua += f" (mailto:{contact_email})"
    session.headers.update({"User-Agent": ua, "Accept": "application/json"})
    return session


def fetch_journal_crossref(
    session: requests.Session,
    journal: Journal,
    cutoff_date: date,
    max_age_cutoff: date,
    exclude_patterns: list[re.Pattern[str]],
    max_pages: int = 5,
    timeout: int = 30,
) -> tuple[list[Paper], Optional[str]]:
    """Fetch newly created journal articles from Crossref for all ISSNs of a journal."""
    issn_filters = [f"issn:{issn.strip()}" for issn in journal.issns if issn.strip()]
    if not issn_filters:
        return [], f"No ISSNs configured for {journal.name}"

    filter_str = ",".join(
        issn_filters
        + [
            f"from-created-date:{cutoff_date.isoformat()}",
            "type:journal-article",
        ]
    )

    papers: list[Paper] = []
    seen_local: set[str] = set()
    cursor = "*"

    for page_num in range(max_pages):
        params = {
            "filter": filter_str,
            "rows": 200,
            "cursor": cursor,
            "select": (
                "DOI,title,author,abstract,created,published-online,"
                "published-print,issued,issue,volume,page,URL,type"
            ),
        }
        try:
            resp = session.get(CROSSREF_WORKS_URL, params=params, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            msg = f"Crossref error for {journal.short_name} (page {page_num + 1}): {exc}"
            logger.warning(msg)
            return papers, msg

        message = payload.get("message", {})
        items = message.get("items", [])
        if not items:
            break

        for item in items:
            doi = normalize_doi(item.get("DOI", ""))
            if not doi or doi in seen_local:
                continue

            titles = item.get("title") or []
            title = clean_title(titles[0]) if titles else ""
            if is_excluded_title(title, exclude_patterns):
                continue

            online_dt = parse_crossref_date(item.get("published-online"))
            issued_dt = parse_crossref_date(item.get("issued"))
            created_dt = parse_crossref_date(item.get("created"))
            pub_dt = online_dt or issued_dt or created_dt

            # Skip back-catalog re-deposits whose actual publication date is old.
            if pub_dt and pub_dt < max_age_cutoff and (
                not online_dt or online_dt < max_age_cutoff
            ):
                continue

            seen_local.add(doi)
            papers.append(
                Paper(
                    doi=doi,
                    title=title,
                    authors=extract_authors(item.get("author")),
                    journal_name=journal.name,
                    journal_short_name=journal.short_name,
                    discipline=journal.discipline,
                    published_date=(pub_dt or date.today()).isoformat(),
                    url=item.get("URL") or f"https://doi.org/{doi}",
                    abstract=clean_abstract(item.get("abstract", "")),
                    is_advance=is_advance_article(item),
                    high_volume_journal=journal.high_volume,
                )
            )

        next_cursor = message.get("next-cursor")
        if not next_cursor or next_cursor == cursor or len(items) < 200:
            break
        cursor = next_cursor
        time.sleep(0.15)

    return papers, None


def enrich_with_openalex(
    session: requests.Session,
    papers: list[Paper],
    contact_email: str = "",
    api_key: Optional[str] = None,
    batch_size: int = 45,
    timeout: int = 30,
) -> list[str]:
    """Batch-enrich papers with OpenAlex abstracts, OA PDF links, and topic domains."""
    warnings: list[str] = []
    if not papers:
        return warnings

    by_doi = {paper.doi: paper for paper in papers}
    dois = list(by_doi.keys())

    for start in range(0, len(dois), batch_size):
        chunk = dois[start : start + batch_size]
        doi_filter = "|".join(f"https://doi.org/{d}" for d in chunk)
        params: dict[str, Any] = {
            "filter": f"doi:{doi_filter}",
            "per-page": len(chunk),
            "select": "doi,abstract_inverted_index,open_access,primary_topic",
        }
        if contact_email:
            params["mailto"] = contact_email
        if api_key:
            params["api_key"] = api_key

        try:
            resp = session.get(OPENALEX_WORKS_URL, params=params, timeout=timeout)
            resp.raise_for_status()
            results = resp.json().get("results", [])
        except Exception as exc:
            msg = f"OpenAlex enrichment warning (batch {start // batch_size + 1}): {exc}"
            logger.warning(msg)
            warnings.append(msg)
            continue

        for work in results:
            work_doi = normalize_doi(work.get("doi") or "")
            paper = by_doi.get(work_doi)
            if not paper:
                continue

            if not paper.abstract:
                reconstructed = reconstruct_openalex_abstract(
                    work.get("abstract_inverted_index")
                )
                if reconstructed:
                    paper.abstract = reconstructed

            oa_info = work.get("open_access") or {}
            if isinstance(oa_info, dict) and oa_info.get("oa_url"):
                paper.oa_url = str(oa_info["oa_url"])

            primary_topic = work.get("primary_topic") or {}
            if isinstance(primary_topic, dict):
                domain = primary_topic.get("domain") or {}
                field_obj = primary_topic.get("field") or {}
                if isinstance(domain, dict) and domain.get("display_name"):
                    paper.openalex_domain = str(domain["display_name"])
                if isinstance(field_obj, dict) and field_obj.get("display_name"):
                    paper.openalex_field = str(field_obj["display_name"])

        time.sleep(0.15)

    return warnings


def should_keep_high_volume_paper(paper: Paper, keywords: list[str]) -> bool:
    """Keep papers from Nature/Science/PNAS that are plausible matches.

    Always keeps papers not yet classified by OpenAlex (fresh publications),
    social-science / CS / management / econ papers, or papers explicitly
    mentioning unambiguous governance/social-science stems.
    """
    if not paper.high_volume_journal:
        return True
    if not paper.openalex_domain and not paper.openalex_field:
        return True
    if paper.openalex_domain == "Social Sciences":
        return True
    if paper.openalex_field in HIGH_VOLUME_KEEP_FIELDS:
        return True

    haystack = f"{paper.title} {paper.abstract}".lower()
    if any(stem in haystack for stem in HIGH_VOLUME_STRICT_STEMS):
        return True
    return False


def fetch_all_papers(
    journals: list[Journal],
    lookback_days: int,
    max_age_days: int,
    exclude_title_patterns: list[str],
    keywords: list[str],
    contact_email: str = "",
    openalex_api_key: Optional[str] = None,
    today: Optional[date] = None,
) -> tuple[list[Paper], list[str]]:
    today = today or date.today()
    cutoff_date = today - timedelta(days=lookback_days)
    max_age_cutoff = today - timedelta(days=max_age_days)
    compiled_patterns = [re.compile(p, re.IGNORECASE) for p in exclude_title_patterns]

    session = build_session(contact_email)
    all_papers: list[Paper] = []
    seen_dois: set[str] = set()
    warnings: list[str] = []

    for journal in journals:
        logger.info("Fetching %s (%s)...", journal.short_name, ", ".join(journal.issns))
        journal_papers, warn = fetch_journal_crossref(
            session=session,
            journal=journal,
            cutoff_date=cutoff_date,
            max_age_cutoff=max_age_cutoff,
            exclude_patterns=compiled_patterns,
        )
        if warn:
            warnings.append(warn)
        for paper in journal_papers:
            if paper.doi not in seen_dois:
                seen_dois.add(paper.doi)
                all_papers.append(paper)
        time.sleep(0.1)

    logger.info("Fetched %d unique papers from Crossref. Enriching via OpenAlex...", len(all_papers))
    oa_warnings = enrich_with_openalex(
        session=session,
        papers=all_papers,
        contact_email=contact_email,
        api_key=openalex_api_key or os.getenv("OPENALEX_API_KEY") or None,
    )
    warnings.extend(oa_warnings)

    filtered = [p for p in all_papers if should_keep_high_volume_paper(p, keywords)]
    skipped_hv = len(all_papers) - len(filtered)
    if skipped_hv:
        logger.info(
            "Pre-filtered %d non-relevant natural-science items from high-volume journals.",
            skipped_hv,
        )
    return filtered, warnings
