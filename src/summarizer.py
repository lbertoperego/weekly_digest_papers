from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Optional

import requests

from .models import Paper, ReviewedPaper
from .state import normalize_doi

logger = logging.getLogger(__name__)

GITHUB_MODELS_URL = "https://models.github.ai/inference/chat/completions"

DEFAULT_METHODOLOGIES = [
    "Survey Experiment",
    "Field Experiment",
    "Quasi/Natural Experiment",
    "Descriptive",
    "Qualitative",
    "Computational Methods",
]

# Abstract-only regex heuristics for zero-AI keyword fallback mode.
METHODOLOGY_PATTERNS: list[tuple[str, list[re.Pattern[str]]]] = [
    (
        "Survey Experiment",
        [
            re.compile(r"\bsurvey experiment", re.IGNORECASE),
            re.compile(r"\bconjoint\b", re.IGNORECASE),
            re.compile(r"\bvignette experiment", re.IGNORECASE),
            re.compile(r"\blist experiment", re.IGNORECASE),
            re.compile(r"\bonline experiment", re.IGNORECASE),
            re.compile(r"\bexperimental vignette", re.IGNORECASE),
        ],
    ),
    (
        "Field Experiment",
        [
            re.compile(r"\bfield experiment", re.IGNORECASE),
            re.compile(r"\brandomized controlled trial", re.IGNORECASE),
            re.compile(r"\brandomised controlled trial", re.IGNORECASE),
            re.compile(r"\bRCT\b"),
            re.compile(r"\brandomized (?:field )?intervention", re.IGNORECASE),
            re.compile(r"\blab-in-the-field", re.IGNORECASE),
            re.compile(r"\bfield randomization", re.IGNORECASE),
        ],
    ),
    (
        "Quasi/Natural Experiment",
        [
            re.compile(r"\bquasi[- ]?experiment", re.IGNORECASE),
            re.compile(r"\bnatural experiment", re.IGNORECASE),
            re.compile(r"\bdifference[- ]in[- ]differences", re.IGNORECASE),
            re.compile(r"\bregression discontinuity", re.IGNORECASE),
            re.compile(r"\binstrumental variable", re.IGNORECASE),
            re.compile(r"\bsynthetic control", re.IGNORECASE),
            re.compile(r"\bstaggered (?:adoption|rollout|implementation)", re.IGNORECASE),
            re.compile(r"\bevent study", re.IGNORECASE),
            re.compile(r"\bexogenous (?:shock|variation|change)", re.IGNORECASE),
        ],
    ),
    (
        "Qualitative",
        [
            re.compile(r"\bqualitative\b", re.IGNORECASE),
            re.compile(r"\bcase stud(?:y|ies)\b", re.IGNORECASE),
            re.compile(r"\binterview(?:s|ing|ed)?\b", re.IGNORECASE),
            re.compile(r"\bethnograph", re.IGNORECASE),
            re.compile(r"\bq[- ]methodolog", re.IGNORECASE),
            re.compile(r"\bprocess tracing\b", re.IGNORECASE),
            re.compile(r"\bfocus group", re.IGNORECASE),
            re.compile(r"\barchival\b", re.IGNORECASE),
            re.compile(r"\bparticipant observation\b", re.IGNORECASE),
        ],
    ),
    (
        "Computational Methods",
        [
            re.compile(r"\bcomputational\b", re.IGNORECASE),
            re.compile(r"\bmachine learning\b", re.IGNORECASE),
            re.compile(r"\bdeep learning\b", re.IGNORECASE),
            re.compile(r"\bneural network", re.IGNORECASE),
            re.compile(r"\bcomputer vision\b", re.IGNORECASE),
            re.compile(r"\bnatural language processing\b", re.IGNORECASE),
            re.compile(r"\btext[- ]as[- ]data\b", re.IGNORECASE),
            re.compile(r"\btopic model", re.IGNORECASE),
            re.compile(r"\bagent[- ]based model", re.IGNORECASE),
            re.compile(r"\b(?:simulation|monte carlo)\b", re.IGNORECASE),
            re.compile(r"\bweb scraping\b", re.IGNORECASE),
        ],
    ),
    (
        "Descriptive",
        [
            re.compile(r"\bdescriptive\b", re.IGNORECASE),
            re.compile(r"\bsystematic review\b", re.IGNORECASE),
            re.compile(r"\bmeta[- ]analysis\b", re.IGNORECASE),
            re.compile(r"\bliterature review\b", re.IGNORECASE),
            re.compile(r"\bobservational (?:data|study|evidence)\b", re.IGNORECASE),
            re.compile(r"\bcross[- ]sectional\b", re.IGNORECASE),
            re.compile(r"\bpanel data\b", re.IGNORECASE),
            re.compile(r"\blongitudinal (?:data|survey|analysis)\b", re.IGNORECASE),
            re.compile(r"\bsurvey data\b", re.IGNORECASE),
            re.compile(r"\badministrative data\b", re.IGNORECASE),
        ],
    ),
]


def infer_methodologies_from_abstract(
    abstract: str,
    allowed_methodologies: Optional[list[str]] = None,
) -> list[str]:
    """Infer methodology flags strictly from the paper abstract (never the title)."""
    if not abstract or not abstract.strip():
        return []

    allowed = set(allowed_methodologies or DEFAULT_METHODOLOGIES)
    matched: list[str] = []
    for label, patterns in METHODOLOGY_PATTERNS:
        if label not in allowed:
            continue
        if any(pat.search(abstract) for pat in patterns):
            matched.append(label)

    # Avoid pairing "Descriptive" with a stronger causal/experimental identification
    # method unless "descriptive" is explicitly stated in the abstract.
    if (
        "Descriptive" in matched
        and len(matched) > 1
        and not re.search(r"\bdescriptive\b", abstract, re.IGNORECASE)
    ):
        matched = [m for m in matched if m != "Descriptive"]

    return matched[:2]


def _normalize_methodologies(
    raw_methods: Any,
    abstract: str,
    allowed_methodologies: list[str],
) -> list[str]:
    """Keep only valid methodology labels and enforce abstract-only constraint."""
    if not abstract or not abstract.strip():
        return []
    if not raw_methods or not isinstance(raw_methods, list):
        return []
    lookup = {m.lower(): m for m in allowed_methodologies}
    cleaned: list[str] = []
    for item in raw_methods:
        key = str(item).strip().lower()
        canonical = lookup.get(key)
        if canonical and canonical not in cleaned:
            cleaned.append(canonical)
    return cleaned[:2]


def _get_gemini_schema() -> type[Any]:
    from pydantic import BaseModel, Field

    class PaperAssessment(BaseModel):
        paper_id: int = Field(
            ge=1,
            description="Exact integer PAPER_ID of the paper from the candidate list.",
        )
        relevance_score: int = Field(
            ge=1,
            le=10,
            description="Relevance to the scholar's interests from 1 (irrelevant) to 10 (must-read).",
        )
        matched_topics: list[str] = Field(
            default_factory=list,
            description="1 to 3 topic labels from the provided topic list.",
        )
        methodologies: list[str] = Field(
            default_factory=list,
            description=(
                "0 to 2 methodology labels strictly from the allowed list, inferred ONLY "
                "from what is stated in the abstract. Return [] if the abstract is missing "
                "or the method cannot be determined from the abstract."
            ),
        )
        summary: str = Field(
            default="",
            description="2-3 concise sentences summarizing the research question, method/data (if known), and main finding.",
        )
        why_it_matters: str = Field(
            default="",
            description="1 short sentence explaining why this paper fits the scholar's research interests.",
        )

    class BatchReviewResponse(BaseModel):
        relevant_papers: list[PaperAssessment] = Field(
            default_factory=list,
            description="Only complete research papers scoring at or above the minimum relevance threshold.",
        )

    return BatchReviewResponse


def _truncate(text: str, max_chars: int = 1600) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def _build_batch_prompt(
    papers: list[Paper],
    profile: str,
    topics: list[str],
    methodologies: list[str],
    min_score: int,
    include_json_schema_hint: bool = False,
    max_abstract_chars: int = 1600,
) -> str:
    topics_str = ", ".join(topics)
    methods_str = ", ".join(methodologies)
    entries: list[str] = []
    for idx, p in enumerate(papers, start=1):
        abstract_text = (
            _truncate(p.abstract, max_chars=max_abstract_chars)
            if p.abstract
            else "(No abstract available—do NOT guess methodology.)"
        )
        advance_tag = " [Advance Article]" if p.is_advance else ""
        entries.append(
            f"PAPER_ID: {idx}\n"
            f"Journal: {p.journal_name} ({p.discipline}){advance_tag}\n"
            f"Title: {p.title}\n"
            f"Authors: {p.authors_display}\n"
            f"Abstract: {abstract_text}"
        )

    schema_hint = ""
    if include_json_schema_hint:
        schema_hint = (
            '\nReturn ONLY valid JSON matching this exact shape:\n'
            '{"relevant_papers": [{"paper_id": 1, "relevance_score": 8, '
            '"matched_topics": ["Topic 1"], "methodologies": ["Survey Experiment"], '
            '"summary": "2-3 sentences.", "why_it_matters": "1 sentence."}]}\n'
        )

    papers_block = "\n\n---\n\n".join(entries)
    return (
        "You are an expert academic research assistant curating a weekly Monday digest.\n\n"
        f"SCHOLAR'S RESEARCH PROFILE:\n{profile.strip()}\n\n"
        f"ALLOWED TOPIC LABELS (pick 1-3 per relevant paper):\n{topics_str}\n\n"
        f"ALLOWED METHODOLOGY LABELS (pick 0-2 strictly from what can be understood from the ABSTRACT ONLY):\n{methods_str}\n"
        "Methodology definitions:\n"
        "- Survey Experiment: conjoint, vignette, list, or randomized online/survey experiments.\n"
        "- Field Experiment: randomized controlled trials (RCTs), field or lab-in-the-field interventions.\n"
        "- Quasi/Natural Experiment: difference-in-differences, RDD, instrumental variables, synthetic control, exogenous shocks.\n"
        "- Descriptive: observational quantitative analysis, cross-sectional/panel regressions without quasi-experimental design, systematic reviews, measurement.\n"
        "- Qualitative: case studies, interviews, ethnography, Q-methodology, process tracing, archival qualitative analysis.\n"
        "- Computational Methods: machine learning, NLP/text-as-data, computer vision, LLMs as method, topic modeling, agent-based/computational simulation.\n\n"
        "INSTRUCTIONS:\n"
        f"- ONLY include COMPLETE, original research papers with relevance_score >= {min_score} in `relevant_papers`.\n"
        "- STRICTLY EXCLUDE editorials, editors' notes, commentaries, essays, perspectives, viewpoints, book reviews, letters, replies/rejoinders, and short non-research columns.\n"
        "- Be selective: exclude tangentially related papers or purely natural-science papers unrelated to the topics.\n"
        "- Match concepts semantically (e.g., UK/US spelling variants, civil service recruitment -> Bureaucratic Selection, "
        "metric manipulation / Goodhart's law / upcoding -> Targeting & Gaming, politicization -> Patronage).\n"
        "- For `methodologies`, judge STRICTLY from the abstract text alone; if no abstract is provided or the method is unclear/purely formal theory not matching the 6 categories, return [].\n"
        "- For each selected paper, write a crisp 2-3 sentence `summary` (grounded strictly in the provided title/abstract; "
        "if no abstract is provided, state briefly what the title indicates without inventing findings) and a 1-sentence "
        "`why_it_matters`.\n"
        "- Return the EXACT integer `paper_id` corresponding to the paper you summarized."
        f"{schema_hint}\n\n"
        f"CANDIDATE PAPERS:\n\n{papers_block}"
    )


def _call_gemini_structured(
    client: Any,
    models_to_try: list[str],
    prompt: str,
    schema: type[Any],
) -> tuple[Any, str]:
    from google.genai import types

    last_exc: Optional[Exception] = None
    dead_models: list[str] = []
    for model_name in list(models_to_try):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.2,
                ),
            )
            if response.parsed is not None:
                # Promote working model to the front for subsequent batches.
                if models_to_try[0] != model_name:
                    models_to_try.remove(model_name)
                    models_to_try.insert(0, model_name)
                return response.parsed, model_name
            if response.text:
                if models_to_try[0] != model_name:
                    models_to_try.remove(model_name)
                    models_to_try.insert(0, model_name)
                return schema.model_validate_json(response.text), model_name
            raise RuntimeError(f"Empty response from Gemini model {model_name}")
        except Exception as exc:
            err_text = str(exc)
            logger.warning("Gemini model '%s' failed: %s", model_name, exc)
            last_exc = exc
            if "404" in err_text or "NOT_FOUND" in err_text:
                dead_models.append(model_name)
            elif any(code in err_text for code in ("401", "402", "API_KEY_INVALID")):
                # Fatal account/key error; skip remaining Gemini models immediately.
                break

    for dead in dead_models:
        if dead in models_to_try:
            models_to_try.remove(dead)

    raise RuntimeError(f"All Gemini models failed ({models_to_try}): {last_exc}")


def _call_github_models_json(
    token: str,
    model: str,
    prompt: str,
    timeout: int = 60,
) -> dict[str, Any]:
    resp = requests.post(
        GITHUB_MODELS_URL,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": "You are a precise academic research assistant. Always respond with valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    return json.loads(cleaned)


def _review_with_github_models(
    papers: list[Paper],
    profile: str,
    topics: list[str],
    methodologies: list[str],
    token: str,
    model: str,
    min_relevance_score: int,
    max_papers: int,
    batch_size: int,
) -> list[ReviewedPaper]:
    by_doi = {p.doi: p for p in papers}
    reviewed: list[ReviewedPaper] = []
    any_succeeded = False
    errors: list[str] = []

    for start in range(0, len(papers), batch_size):
        chunk = papers[start : start + batch_size]
        prompt = _build_batch_prompt(
            chunk,
            profile,
            topics,
            methodologies,
            min_relevance_score,
            include_json_schema_hint=True,
            max_abstract_chars=900,
        )
        try:
            data = _call_github_models_json(token=token, model=model, prompt=prompt)
            any_succeeded = True
            for item in data.get("relevant_papers", []):
                if not isinstance(item, dict):
                    continue
                paper: Optional[Paper] = None
                raw_pid = item.get("paper_id")
                if isinstance(raw_pid, int) and 1 <= raw_pid <= len(chunk):
                    paper = chunk[raw_pid - 1]
                elif item.get("doi"):
                    paper = by_doi.get(normalize_doi(str(item.get("doi", ""))))
                score = int(item.get("relevance_score", 0))
                if not paper or score < min_relevance_score:
                    continue
                matched = item.get("matched_topics") or ["General Match"]
                methods = _normalize_methodologies(
                    item.get("methodologies"), paper.abstract, methodologies
                )
                reviewed.append(
                    ReviewedPaper(
                        paper=paper,
                        relevance_score=max(1, min(10, score)),
                        matched_topics=[str(t) for t in matched[:3]],
                        methodologies=methods,
                        summary=str(item.get("summary", "")).strip(),
                        why_it_matters=str(item.get("why_it_matters", "")).strip(),
                    )
                )
        except Exception as exc:
            logger.warning("GitHub Models batch failed (%s): %s", model, exc)
            errors.append(str(exc))

    if not any_succeeded:
        raise RuntimeError("; ".join(errors) or "GitHub Models returned no batches")

    deduped: dict[str, ReviewedPaper] = {}
    for item in reviewed:
        existing = deduped.get(item.paper.doi)
        if not existing or item.relevance_score > existing.relevance_score:
            deduped[item.paper.doi] = item

    return sorted(
        deduped.values(),
        key=lambda r: (r.relevance_score, r.paper.published_date),
        reverse=True,
    )[:max_papers]


def summarize_with_keywords(
    papers: list[Paper],
    keywords: list[str],
    topics: list[str],
    methodologies: Optional[list[str]] = None,
    max_papers: int = 20,
) -> list[ReviewedPaper]:
    """Zero-AI fallback: rank papers by keyword hits in title (2x) and abstract (1x)."""
    cleaned_kws = [kw.strip().lower() for kw in keywords if kw.strip()]
    compiled = [
        (kw, re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE))
        for kw in cleaned_kws
    ]
    allowed_methods = methodologies or DEFAULT_METHODOLOGIES

    scored: list[ReviewedPaper] = []
    for paper in papers:
        title_hits = [kw for kw, pat in compiled if pat.search(paper.title)]
        abstract_hits = [
            kw for kw, pat in compiled if paper.abstract and pat.search(paper.abstract)
        ]
        unique_hits = list(dict.fromkeys(title_hits + abstract_hits))
        if not unique_hits:
            continue

        raw_points = 2 * len(set(title_hits)) + len(set(abstract_hits))
        score = min(10, 5 + raw_points)
        excerpt = (
            _truncate(paper.abstract, 420)
            if paper.abstract
            else "Abstract not provided in Crossref/OpenAlex metadata—open DOI link to read."
        )
        matched_display = [kw.title() for kw in unique_hits[:3]]
        inferred_methods = infer_methodologies_from_abstract(
            paper.abstract, allowed_methods
        )
        scored.append(
            ReviewedPaper(
                paper=paper,
                relevance_score=score,
                matched_topics=matched_display or (topics[:1] if topics else ["Keyword Match"]),
                methodologies=inferred_methods,
                summary=excerpt,
                why_it_matters=f"Matched keywords: {', '.join(unique_hits[:6])}.",
            )
        )

    scored.sort(key=lambda r: (r.relevance_score, r.paper.published_date), reverse=True)
    return scored[:max_papers]


def review_and_compile(
    papers: list[Paper],
    profile: str,
    topics: list[str],
    keywords: list[str],
    methodologies: Optional[list[str]] = None,
    primary_model: str = "gemini-3.8-flash",
    fallback_models: Optional[list[str]] = None,
    github_models_fallback: Optional[str] = "openai/gpt-4o-mini",
    min_relevance_score: int = 6,
    max_papers: int = 20,
    batch_size: int = 35,
    force_keyword_only: bool = False,
) -> tuple[list[ReviewedPaper], str, Optional[str], Optional[str]]:
    """Return (selected_papers, mode, model_used, fallback_reason).

    Provider chain (all free tier):
      1. Google Gemini API (`GEMINI_API_KEY`)
      2. GitHub Models API (`GITHUB_TOKEN` in GitHub Actions, `permissions: models: read`)
      3. Local keyword-matching fallback
    """
    if not papers:
        return [], "empty", None, None

    allowed_methods = methodologies or DEFAULT_METHODOLOGIES

    if force_keyword_only:
        reason = "Keyword-only mode requested via CLI."
        logger.info(reason)
        selected = summarize_with_keywords(
            papers=papers,
            keywords=keywords,
            topics=topics,
            methodologies=allowed_methods,
            max_papers=max_papers,
        )
        return selected, "keyword_fallback", None, reason

    gemini_error: Optional[str] = None
    gemini_fatal = False
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    gh_token = os.getenv("GITHUB_TOKEN", "").strip()

    gemini_client: Any = None
    gemini_schema: Any = None
    models_to_try: list[str] = [primary_model] + [
        m for m in (fallback_models or []) if m != primary_model
    ]

    if api_key:
        try:
            from google import genai
            from google.genai import types

            gemini_schema = _get_gemini_schema()
            gemini_client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=90_000),
            )
        except Exception as exc:
            gemini_error = str(exc)
            gemini_fatal = True
            logger.warning("Could not initialize Gemini client: %s", exc)
    else:
        gemini_error = "GEMINI_API_KEY is not set"
        gemini_fatal = True

    by_doi = {p.doi: p for p in papers}
    reviewed: list[ReviewedPaper] = []
    providers_used: list[str] = []
    models_used: list[str] = []
    fallback_notes: list[str] = []

    total_batches = (len(papers) + batch_size - 1) // batch_size
    for batch_idx, start in enumerate(range(0, len(papers), batch_size), start=1):
        chunk = papers[start : start + batch_size]
        batch_done = False

        # Tier 1: Google Gemini API (with 1 brief retry if every model 503s).
        if gemini_client is not None and not gemini_fatal and models_to_try:
            prompt = _build_batch_prompt(
                chunk, profile, topics, allowed_methods, min_relevance_score
            )
            for attempt in range(2):
                logger.info(
                    "Scoring batch %d/%d (%d papers) with Gemini (%s, attempt %d/2)...",
                    batch_idx,
                    total_batches,
                    len(chunk),
                    models_to_try[0],
                    attempt + 1,
                )
                try:
                    parsed, used_model = _call_gemini_structured(
                        client=gemini_client,
                        models_to_try=models_to_try,
                        prompt=prompt,
                        schema=gemini_schema,
                    )
                    batch_done = True
                    if "gemini" not in providers_used:
                        providers_used.append("gemini")
                    if used_model not in models_used:
                        models_used.append(used_model)
                    for item in parsed.relevant_papers:
                        if not (1 <= item.paper_id <= len(chunk)):
                            continue
                        paper = chunk[item.paper_id - 1]
                        if item.relevance_score < min_relevance_score:
                            continue
                        methods = _normalize_methodologies(
                            item.methodologies, paper.abstract, allowed_methods
                        )
                        reviewed.append(
                            ReviewedPaper(
                                paper=paper,
                                relevance_score=item.relevance_score,
                                matched_topics=item.matched_topics or ["General Match"],
                                methodologies=methods,
                                summary=item.summary.strip(),
                                why_it_matters=item.why_it_matters.strip(),
                            )
                        )
                    break
                except Exception as exc:
                    err_text = str(exc)
                    gemini_error = err_text
                    if any(code in err_text for code in ("401", "402", "API_KEY_INVALID")):
                        gemini_fatal = True
                        break
                    if attempt == 0 and ("503" in err_text or "429" in err_text or "UNAVAILABLE" in err_text):
                        logger.info("Transient Gemini 503/429 on batch %d; retrying in 5s...", batch_idx)
                        time.sleep(5)
                        continue
                    break

        # Tier 2: Free GitHub Models API (automatic per-batch fallback in GitHub Actions).
        if not batch_done and gh_token and github_models_fallback:
            logger.info(
                "Falling back batch %d/%d (%d papers) to GitHub Models (%s)...",
                batch_idx,
                total_batches,
                len(chunk),
                github_models_fallback,
            )
            try:
                gh_reviewed = _review_with_github_models(
                    papers=chunk,
                    profile=profile,
                    topics=topics,
                    methodologies=allowed_methods,
                    token=gh_token,
                    model=github_models_fallback,
                    min_relevance_score=min_relevance_score,
                    max_papers=len(chunk),
                    batch_size=12,
                )
                reviewed.extend(gh_reviewed)
                batch_done = True
                if "github_models" not in providers_used:
                    providers_used.append("github_models")
                if github_models_fallback not in models_used:
                    models_used.append(github_models_fallback)
            except Exception as exc:
                logger.warning("GitHub Models fallback failed on batch %d: %s", batch_idx, exc)
                fallback_notes.append(f"Batch {batch_idx}: GitHub Models failed ({exc})")

        # Tier 3: Keyword fallback for this batch so zero papers are ever dropped.
        if not batch_done:
            logger.warning(
                "Using keyword fallback for batch %d/%d (%d papers).",
                batch_idx,
                total_batches,
                len(chunk),
            )
            kw_reviewed = summarize_with_keywords(
                papers=chunk,
                keywords=keywords,
                topics=topics,
                methodologies=allowed_methods,
                max_papers=len(chunk),
            )
            reviewed.extend(kw_reviewed)
            if "keyword_fallback" not in providers_used:
                providers_used.append("keyword_fallback")
            fallback_notes.append(f"Batch {batch_idx}: keyword fallback ({gemini_error})")

        if batch_idx < total_batches:
            time.sleep(1.5)

    deduped: dict[str, ReviewedPaper] = {}
    for item in reviewed:
        existing = deduped.get(item.paper.doi)
        if not existing or item.relevance_score > existing.relevance_score:
            deduped[item.paper.doi] = item

    selected = sorted(
        deduped.values(),
        key=lambda r: (r.relevance_score, r.paper.published_date),
        reverse=True,
    )[:max_papers]

    if "gemini" in providers_used and "github_models" in providers_used:
        return selected, "gemini", " + ".join(models_used), None
    if "gemini" in providers_used:
        return selected, "gemini", " + ".join(models_used), None
    if "github_models" in providers_used:
        return selected, "github_models", github_models_fallback, None

    reason = (
        "; ".join(fallback_notes)
        if fallback_notes
        else f"{gemini_error or 'No AI provider available'}; used automatic keyword fallback."
    )
    return selected, "keyword_fallback", None, reason
