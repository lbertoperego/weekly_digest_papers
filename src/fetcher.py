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

# OpenAlex work types that are NOT complete research papers.
EXCLUDED_OPENALEX_TYPES = {
    "editorial",
    "letter",
    "erratum",
    "paratext",
    "book-review",
    "retraction",
    "peer-review",
}

EDITORIAL_AFFILIATION_RE = re.compile(
    r"\b(?:editor-in-chief|executive editor|senior editor|managing editor|deputy editor|editorial board|editors? of the)\b",
    re.IGNORECASE,
)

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


def clean_affiliation(raw: str, max_chars: int = 90) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    text = re.sub(r"<[^>]+>", " ", text)
    # Remove email addresses or correspondence notes often embedded in raw affiliations.
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"\b(?:e-?mail|correspondence)\s*:?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip(" ,;.-")
    if len(text) <= max_chars:
        return text
    truncated = text[: max_chars - 1].rsplit(",", 1)[0].strip(" ,;.-")
    if len(truncated) >= 25:
        return truncated + "…"
    return text[: max_chars - 1].rstrip(" ,;.-") + "…"


def extract_authors_and_affiliations(
    raw_authors: Optional[list[dict[str, Any]]],
) -> tuple[list[str], dict[str, str]]:
    if not raw_authors:
        return [], {}
    names: list[str] = []
    affiliations: dict[str, str] = {}
    for author in raw_authors:
        if not isinstance(author, dict):
            continue
        given = (author.get("given") or "").strip()
        family = (author.get("family") or "").strip()
        name = (author.get("name") or "").strip()
        if given and family:
            full_name = f"{given} {family}"
        elif family:
            full_name = family
        elif name:
            full_name = name
        else:
            continue
        names.append(full_name)

        raw_affs = author.get("affiliation") or []
        cleaned_affs: list[str] = []
        if isinstance(raw_affs, list):
            for aff_obj in raw_affs:
                if isinstance(aff_obj, dict) and aff_obj.get("name"):
                    cleaned = clean_affiliation(str(aff_obj["name"]))
                    if cleaned and cleaned not in cleaned_affs:
                        cleaned_affs.append(cleaned)
        if cleaned_affs:
            affiliations[full_name] = "; ".join(cleaned_affs[:2])
    return names, affiliations


def extract_authors(raw_authors: Optional[list[dict[str, Any]]]) -> list[str]:
    names, _ = extract_authors_and_affiliations(raw_authors)
    return names


def merge_openalex_authorships(
    paper: Paper,
    authorships: Optional[list[dict[str, Any]]],
) -> None:
    """Enrich paper author affiliations using OpenAlex authorships.

    Prefers OpenAlex's clean canonical institution display names over verbose
    raw Crossref strings, falling back to raw affiliation strings only when an
    author has no existing affiliation.
    """
    if not authorships or not isinstance(authorships, list):
        return

    oa_entries: list[tuple[str, str, str]] = []
    for entry in authorships:
        if not isinstance(entry, dict):
            continue
        author_obj = entry.get("author") or {}
        oa_name = (
            str(author_obj.get("display_name") or "").strip()
            if isinstance(author_obj, dict)
            else ""
        )

        inst_names: list[str] = []
        for inst in entry.get("institutions") or []:
            if isinstance(inst, dict) and inst.get("display_name"):
                name = str(inst["display_name"]).strip()
                if name and name not in inst_names:
                    inst_names.append(name)
        canonical_aff = "; ".join(inst_names[:2])

        raw_aff = ""
        raw_list = entry.get("raw_affiliation_strings") or []
        if isinstance(raw_list, list) and raw_list:
            raw_aff = clean_affiliation(str(raw_list[0]))

        oa_entries.append((oa_name, canonical_aff, raw_aff))

    if not oa_entries:
        return

    if not paper.authors:
        for oa_name, canonical_aff, raw_aff in oa_entries:
            if not oa_name:
                continue
            paper.authors.append(oa_name)
            chosen = canonical_aff or raw_aff
            if chosen:
                paper.author_affiliations[oa_name] = chosen
        return

    if len(oa_entries) == len(paper.authors):
        for paper_author, (_, canonical_aff, raw_aff) in zip(paper.authors, oa_entries):
            if canonical_aff:
                paper.author_affiliations[paper_author] = canonical_aff
            elif raw_aff and not paper.author_affiliations.get(paper_author):
                paper.author_affiliations[paper_author] = raw_aff
        return

    # Fallback: match by normalized surname when author counts differ.
    def _surname(name: str) -> str:
        parts = re.findall(r"[a-zA-Z]+", name.lower())
        return parts[-1] if parts else ""

    by_surname: dict[str, tuple[str, str]] = {}
    for oa_name, canonical_aff, raw_aff in oa_entries:
        sn = _surname(oa_name)
        if sn and sn not in by_surname and (canonical_aff or raw_aff):
            by_surname[sn] = (canonical_aff, raw_aff)

    for paper_author in paper.authors:
        sn = _surname(paper_author)
        if sn in by_surname:
            canonical_aff, raw_aff = by_surname[sn]
            if canonical_aff:
                paper.author_affiliations[paper_author] = canonical_aff
            elif raw_aff and not paper.author_affiliations.get(paper_author):
                paper.author_affiliations[paper_author] = raw_aff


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
            authors, author_affiliations = extract_authors_and_affiliations(
                item.get("author")
            )
            papers.append(
                Paper(
                    doi=doi,
                    title=title,
                    authors=authors,
                    author_affiliations=author_affiliations,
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
            "select": "doi,abstract_inverted_index,open_access,primary_topic,authorships,type",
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

            if work.get("type"):
                paper.openalex_type = str(work["type"]).strip().lower()

            merge_openalex_authorships(paper, work.get("authorships"))

        time.sleep(0.15)

    return warnings


def is_complete_research_paper(paper: Paper) -> bool:
    """Filter out editorials, commentaries, letters, and short non-research columns."""
    if paper.openalex_type and paper.openalex_type in EXCLUDED_OPENALEX_TYPES:
        return False

    # Catch editorials whose author affiliation explicitly identifies journal editorial staff
    # (e.g., "Editor-in-Chief of the Science journals").
    if paper.authors and len(paper.authors) <= 2:
        for aff in paper.author_affiliations.values():
            if aff and EDITORIAL_AFFILIATION_RE.search(aff):
                return False

    # In general-science magazines (Nature/Science/PNAS), perspectives, news essays,
    # and editorials frequently have a single-sentence standfirst (< 30 words) instead
    # of a full structured research abstract.
    if paper.high_volume_journal and paper.abstract:
        if len(paper.abstract.split()) < 30:
            return False

    return True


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

    research_only = [p for p in all_papers if is_complete_research_paper(p)]
    skipped_non_research = len(all_papers) - len(research_only)
    if skipped_non_research:
        logger.info(
            "Filtered out %d editorial/non-research item(s).",
            skipped_non_research,
        )

    filtered = [p for p in research_only if should_keep_high_volume_paper(p, keywords)]
    skipped_hv = len(research_only) - len(filtered)
    if skipped_hv:
        logger.info(
            "Pre-filtered %d non-relevant natural-science items from high-volume journals.",
            skipped_hv,
        )
    return filtered, warnings
