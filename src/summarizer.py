from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Optional

import requests

from .models import Paper, ReviewedPaper
from .state import normalize_doi

logger = logging.getLogger(__name__)

GITHUB_MODELS_URL = "https://models.github.ai/inference/chat/completions"


def _get_gemini_schemas() -> tuple[type[Any], type[Any]]:
    from pydantic import BaseModel, Field

    class PaperAssessment(BaseModel):
        doi: str = Field(description="Exact DOI string of the paper.")
        relevance_score: int = Field(
            ge=1,
            le=10,
            description="Relevance to the scholar's interests from 1 (irrelevant) to 10 (must-read).",
        )
        matched_topics: list[str] = Field(
            default_factory=list,
            description="1 to 3 topic labels from the provided topic list.",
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
            description="Only papers scoring at or above the minimum relevance threshold.",
        )

    class HighlightsResponse(BaseModel):
        highlights: list[str] = Field(
            default_factory=list,
            description="2 to 4 crisp bullet points synthesizing the main themes across this week's selected papers.",
        )

    return BatchReviewResponse, HighlightsResponse


def _truncate(text: str, max_chars: int = 1600) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def _build_batch_prompt(
    papers: list[Paper],
    profile: str,
    topics: list[str],
    min_score: int,
    include_json_schema_hint: bool = False,
) -> str:
    topics_str = ", ".join(topics)
    entries: list[str] = []
    for idx, p in enumerate(papers, start=1):
        abstract_text = (
            _truncate(p.abstract)
            if p.abstract
            else "(No abstract available—judge from title and journal.)"
        )
        advance_tag = " [Advance Article]" if p.is_advance else ""
        entries.append(
            f"[{idx}] DOI: {p.doi}\n"
            f"Journal: {p.journal_name} ({p.discipline}){advance_tag}\n"
            f"Title: {p.title}\n"
            f"Authors: {p.authors_display}\n"
            f"Abstract: {abstract_text}"
        )

    schema_hint = ""
    if include_json_schema_hint:
        schema_hint = (
            '\nReturn ONLY valid JSON matching this exact shape:\n'
            '{"relevant_papers": [{"doi": "...", "relevance_score": 8, '
            '"matched_topics": ["Topic 1"], "summary": "2-3 sentences.", '
            '"why_it_matters": "1 sentence."}]}\n'
        )

    papers_block = "\n\n---\n\n".join(entries)
    return (
        "You are an expert academic research assistant curating a weekly Monday digest.\n\n"
        f"SCHOLAR'S RESEARCH PROFILE:\n{profile.strip()}\n\n"
        f"ALLOWED TOPIC LABELS (pick 1-3 per relevant paper):\n{topics_str}\n\n"
        "INSTRUCTIONS:\n"
        f"- Evaluate every paper below against the scholar's research profile on a 1-10 relevance scale.\n"
        f"- ONLY include papers with relevance_score >= {min_score} in `relevant_papers`.\n"
        "- Be selective: exclude tangentially related papers or purely natural-science papers unrelated to the topics.\n"
        "- Match concepts semantically (e.g., UK/US spelling variants, civil service recruitment -> Bureaucratic Selection, "
        "metric manipulation / Goodhart's law / upcoding -> Targeting & Gaming, politicization -> Patronage).\n"
        "- For each selected paper, write a crisp 2-3 sentence `summary` (grounded strictly in the provided title/abstract; "
        "if no abstract is provided, state briefly what the title indicates without inventing findings) and a 1-sentence "
        "`why_it_matters`.\n"
        "- Return the EXACT `doi` string as given."
        f"{schema_hint}\n\n"
        f"CANDIDATE PAPERS:\n\n{papers_block}"
    )


def _build_highlights_prompt(
    reviewed: list[ReviewedPaper],
    profile: str,
    include_json_schema_hint: bool = False,
) -> str:
    lines = [
        f"- [{r.paper.discipline} | {r.paper.journal_short_name}] {r.paper.title} "
        f"(Topics: {', '.join(r.matched_topics)}; Score: {r.relevance_score}/10) — {r.summary}"
        for r in reviewed
    ]
    schema_hint = (
        '\nReturn ONLY valid JSON: {"highlights": ["bullet 1", "bullet 2"]}'
        if include_json_schema_hint
        else ""
    )
    return (
        "You are writing the 2-4 bullet 'This Week at a Glance' executive summary at the top of a "
        "Monday academic paper digest.\n\n"
        f"SCHOLAR PROFILE:\n{profile.strip()}\n\n"
        "SELECTED PAPERS THIS WEEK:\n"
        + "\n".join(lines)
        + "\n\nReturn 2 to 4 concise, insightful bullet points highlighting key themes, standout papers, "
        "or cross-disciplinary connections. Keep each bullet to 1-2 sentences."
        + schema_hint
    )


def _call_gemini_structured(
    client: Any,
    models_to_try: list[str],
    prompt: str,
    schema: type[Any],
) -> tuple[Any, str]:
    from google.genai import types

    last_exc: Optional[Exception] = None
    for model_name in models_to_try:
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
                return response.parsed, model_name
            if response.text:
                return schema.model_validate_json(response.text), model_name
            raise RuntimeError(f"Empty response from Gemini model {model_name}")
        except Exception as exc:
            logger.warning("Gemini model '%s' failed: %s", model_name, exc)
            last_exc = exc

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
    token: str,
    model: str,
    min_relevance_score: int,
    max_papers: int,
    batch_size: int,
) -> tuple[list[ReviewedPaper], list[str]]:
    by_doi = {p.doi: p for p in papers}
    reviewed: list[ReviewedPaper] = []
    any_succeeded = False
    errors: list[str] = []

    for start in range(0, len(papers), batch_size):
        chunk = papers[start : start + batch_size]
        prompt = _build_batch_prompt(
            chunk, profile, topics, min_relevance_score, include_json_schema_hint=True
        )
        try:
            data = _call_github_models_json(token=token, model=model, prompt=prompt)
            any_succeeded = True
            for item in data.get("relevant_papers", []):
                if not isinstance(item, dict):
                    continue
                doi_key = normalize_doi(str(item.get("doi", "")))
                paper = by_doi.get(doi_key)
                score = int(item.get("relevance_score", 0))
                if not paper or score < min_relevance_score:
                    continue
                matched = item.get("matched_topics") or ["General Match"]
                reviewed.append(
                    ReviewedPaper(
                        paper=paper,
                        relevance_score=max(1, min(10, score)),
                        matched_topics=[str(t) for t in matched[:3]],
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

    selected = sorted(
        deduped.values(),
        key=lambda r: (r.relevance_score, r.paper.published_date),
        reverse=True,
    )[:max_papers]

    highlights: list[str] = []
    if selected:
        try:
            hl_prompt = _build_highlights_prompt(
                selected, profile, include_json_schema_hint=True
            )
            hl_data = _call_github_models_json(token=token, model=model, prompt=hl_prompt)
            highlights = [
                str(h).strip()
                for h in hl_data.get("highlights", [])
                if str(h).strip()
            ]
        except Exception as exc:
            logger.warning("GitHub Models highlights failed: %s", exc)

    return selected, highlights


def summarize_with_keywords(
    papers: list[Paper],
    keywords: list[str],
    topics: list[str],
    max_papers: int = 20,
) -> tuple[list[ReviewedPaper], list[str]]:
    """Zero-AI fallback: rank papers by keyword hits in title (2x) and abstract (1x)."""
    cleaned_kws = [kw.strip().lower() for kw in keywords if kw.strip()]
    compiled = [
        (kw, re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE))
        for kw in cleaned_kws
    ]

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
        scored.append(
            ReviewedPaper(
                paper=paper,
                relevance_score=score,
                matched_topics=matched_display or (topics[:1] if topics else ["Keyword Match"]),
                summary=excerpt,
                why_it_matters=f"Matched keywords: {', '.join(unique_hits[:6])}.",
            )
        )

    scored.sort(key=lambda r: (r.relevance_score, r.paper.published_date), reverse=True)
    selected = scored[:max_papers]

    highlights: list[str] = []
    if selected:
        disciplines = sorted({r.paper.discipline for r in selected})
        highlights.append(
            f"Keyword fallback matched {len(selected)} paper(s) across {', '.join(disciplines)}."
        )
    return selected, highlights


def review_and_compile(
    papers: list[Paper],
    profile: str,
    topics: list[str],
    keywords: list[str],
    primary_model: str = "gemini-3.8-flash",
    fallback_models: Optional[list[str]] = None,
    github_models_fallback: Optional[str] = "openai/gpt-4o-mini",
    min_relevance_score: int = 6,
    max_papers: int = 20,
    batch_size: int = 35,
    force_keyword_only: bool = False,
) -> tuple[list[ReviewedPaper], list[str], str, Optional[str], Optional[str]]:
    """Return (selected_papers, highlights, mode, model_used, fallback_reason).

    Provider chain (all free tier):
      1. Google Gemini API (`GEMINI_API_KEY`)
      2. GitHub Models API (`GITHUB_TOKEN` in GitHub Actions, `permissions: models: read`)
      3. Local keyword-matching fallback
    """
    if not papers:
        return [], [], "empty", None, None

    if force_keyword_only:
        reason = "Keyword-only mode requested via CLI."
        logger.info(reason)
        selected, highlights = summarize_with_keywords(
            papers=papers, keywords=keywords, topics=topics, max_papers=max_papers
        )
        return selected, highlights, "keyword_fallback", None, reason

    gemini_error: Optional[str] = None
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            from google import genai

            BatchReviewResponse, HighlightsResponse = _get_gemini_schemas()
            client = genai.Client(api_key=api_key)
            models_to_try = [primary_model] + [
                m for m in (fallback_models or []) if m != primary_model
            ]
            by_doi = {p.doi: p for p in papers}
            reviewed: list[ReviewedPaper] = []
            model_used: Optional[str] = None
            any_batch_succeeded = False
            batch_errors: list[str] = []

            for start in range(0, len(papers), batch_size):
                chunk = papers[start : start + batch_size]
                prompt = _build_batch_prompt(chunk, profile, topics, min_relevance_score)
                try:
                    parsed, used_model = _call_gemini_structured(
                        client=client,
                        models_to_try=models_to_try,
                        prompt=prompt,
                        schema=BatchReviewResponse,
                    )
                    any_batch_succeeded = True
                    model_used = used_model
                    for item in parsed.relevant_papers:
                        doi_key = normalize_doi(item.doi)
                        paper = by_doi.get(doi_key)
                        if not paper or item.relevance_score < min_relevance_score:
                            continue
                        reviewed.append(
                            ReviewedPaper(
                                paper=paper,
                                relevance_score=item.relevance_score,
                                matched_topics=item.matched_topics or ["General Match"],
                                summary=item.summary.strip(),
                                why_it_matters=item.why_it_matters.strip(),
                            )
                        )
                except Exception as exc:
                    batch_errors.append(str(exc))

            if any_batch_succeeded:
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

                highlights: list[str] = []
                if selected:
                    try:
                        hl_prompt = _build_highlights_prompt(selected, profile)
                        hl_parsed, _ = _call_gemini_structured(
                            client=client,
                            models_to_try=[model_used] if model_used else models_to_try,
                            prompt=hl_prompt,
                            schema=HighlightsResponse,
                        )
                        highlights = [
                            h.strip() for h in hl_parsed.highlights if h.strip()
                        ]
                    except Exception as exc:
                        logger.warning("Could not generate executive highlights: %s", exc)

                return selected, highlights, "gemini", model_used, None

            gemini_error = "; ".join(batch_errors) or "Gemini returned no batches"
        except Exception as exc:
            gemini_error = str(exc)
        logger.warning("Gemini unavailable (%s). Checking GitHub Models fallback...", gemini_error)
    else:
        gemini_error = "GEMINI_API_KEY is not set"

    gh_token = os.getenv("GITHUB_TOKEN", "").strip()
    if gh_token and github_models_fallback:
        try:
            logger.info("Using free GitHub Models fallback (%s)...", github_models_fallback)
            selected, highlights = _review_with_github_models(
                papers=papers,
                profile=profile,
                topics=topics,
                token=gh_token,
                model=github_models_fallback,
                min_relevance_score=min_relevance_score,
                max_papers=max_papers,
                batch_size=min(batch_size, 25),
            )
            return selected, highlights, "github_models", github_models_fallback, None
        except Exception as exc:
            logger.warning("GitHub Models fallback failed: %s", exc)
            reason = f"Gemini ({gemini_error}) and GitHub Models ({exc}) unavailable; used keyword fallback."
    else:
        reason = f"{gemini_error}; used automatic keyword fallback."

    logger.info(reason)
    selected, highlights = summarize_with_keywords(
        papers=papers, keywords=keywords, topics=topics, max_papers=max_papers
    )
    return selected, highlights, "keyword_fallback", None, reason
