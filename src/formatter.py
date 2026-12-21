from __future__ import annotations

import html
from collections import defaultdict

from .models import DigestResult, Journal, ReviewedPaper

DEFAULT_DISCIPLINE_ORDER = [
    "Public Administration",
    "Policy",
    "Political Science",
    "Economics",
    "Management",
    "General Science",
]


def _group_by_discipline(
    papers: list[ReviewedPaper],
    discipline_order: list[str] | None = None,
) -> list[tuple[str, list[ReviewedPaper]]]:
    order = discipline_order or DEFAULT_DISCIPLINE_ORDER
    grouped: dict[str, list[ReviewedPaper]] = defaultdict(list)
    for item in papers:
        grouped[item.paper.discipline].append(item)

    ordered_groups: list[tuple[str, list[ReviewedPaper]]] = []
    seen: set[str] = set()
    for disc in order:
        if disc in grouped:
            ordered_groups.append(
                (
                    disc,
                    sorted(
                        grouped[disc],
                        key=lambda r: (r.relevance_score, r.paper.published_date),
                        reverse=True,
                    ),
                )
            )
            seen.add(disc)
    for disc, items in sorted(grouped.items()):
        if disc not in seen:
            ordered_groups.append(
                (
                    disc,
                    sorted(
                        items,
                        key=lambda r: (r.relevance_score, r.paper.published_date),
                        reverse=True,
                    ),
                )
            )
    return ordered_groups


def _group_journals_by_discipline(
    journals: list[Journal],
    discipline_order: list[str] | None = None,
) -> list[tuple[str, list[Journal]]]:
    order = discipline_order or DEFAULT_DISCIPLINE_ORDER
    grouped: dict[str, list[Journal]] = defaultdict(list)
    for journal in journals:
        grouped[journal.discipline].append(journal)

    ordered: list[tuple[str, list[Journal]]] = []
    seen: set[str] = set()
    for disc in order:
        if disc in grouped:
            ordered.append((disc, grouped[disc]))
            seen.add(disc)
    for disc, items in sorted(grouped.items()):
        if disc not in seen:
            ordered.append((disc, items))
    return ordered


def _format_journal_label(j: Journal) -> str:
    if j.short_name and j.short_name.lower() != j.name.lower():
        return f"{j.name} ({j.short_name})"
    return j.name


def build_subject(result: DigestResult, prefix: str = "[Monday Paper Digest]") -> str:
    count = len(result.selected_papers)
    noun = "paper" if count == 1 else "papers"
    return f"{prefix} {result.run_date} — {count} relevant {noun}"


def render_markdown(
    result: DigestResult,
    discipline_order: list[str] | None = None,
) -> str:
    lines: list[str] = [
        f"# Monday Academic Journal Digest — {result.run_date}",
        "",
        (
            f"*Scanned **{result.total_journals}** journals (last {result.lookback_days} days): "
            f"**{result.total_fetched}** fetched, **{result.total_new_candidates}** new candidates, "
            f"**{len(result.selected_papers)}** selected.*"
        ),
        "",
    ]

    if result.mode == "gemini" and result.model_used:
        lines.append(f"> Curated with Google Gemini (`{result.model_used}`).")
        lines.append("")
    elif result.mode == "keyword_fallback":
        reason = result.fallback_reason or "Keyword fallback mode active."
        lines.append(f"> **Note (Keyword Fallback):** {reason}")
        lines.append("")

    if not result.selected_papers:
        lines.append(
            "No new papers matched your research interests this week across the tracked journals."
        )
        lines.append("")
    else:
        for discipline, items in _group_by_discipline(result.selected_papers, discipline_order):
            lines.append(f"## {discipline} ({len(items)})")
            lines.append("")
            for item in items:
                p = item.paper
                badges: list[str] = [p.journal_short_name]
                if p.is_advance:
                    badges.append("Advance Article")
                badges.append(f"Score {item.relevance_score}/10")
                lines.append(f"### [{p.title}]({p.url})")
                lines.append(
                    f"**{' · '.join(badges)}** | {p.authors_display} | Published: {p.published_date}"
                )
                meta_tags: list[str] = []
                if item.methodologies:
                    meta_tags.append(f"*Methodology:* {', '.join(item.methodologies)}")
                if item.matched_topics:
                    meta_tags.append(f"*Topics:* {', '.join(item.matched_topics)}")
                if meta_tags:
                    lines.append(" | ".join(meta_tags))
                lines.append("")
                if item.summary:
                    lines.append(item.summary)
                    lines.append("")
                if item.why_it_matters:
                    lines.append(f"**Why it matters:** {item.why_it_matters}")
                    lines.append("")
                if p.oa_url:
                    lines.append(f"[Open Access PDF]({p.oa_url})")
                    lines.append("")

    if result.warnings:
        lines.append("---")
        lines.append("### Fetch Warnings")
        for warn in result.warnings:
            lines.append(f"- {warn}")
        lines.append("")

    if result.journals:
        lines.append("---")
        lines.append(f"### Included Journals ({len(result.journals)})")
        for discipline, items in _group_journals_by_discipline(result.journals, discipline_order):
            names = ", ".join(_format_journal_label(j) for j in items)
            lines.append(f"- **{discipline}:** {names}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def render_plain_text(
    result: DigestResult,
    discipline_order: list[str] | None = None,
) -> str:
    return render_markdown(result, discipline_order)


def render_html(
    result: DigestResult,
    discipline_order: list[str] | None = None,
) -> str:
    esc = html.escape
    mode_banner = ""
    if result.mode == "gemini" and result.model_used:
        mode_banner = (
            f'<div style="font-size:12px;color:#475569;margin-top:6px;">'
            f'Curated by Google Gemini (<code>{esc(result.model_used)}</code>)</div>'
        )
    elif result.mode == "keyword_fallback":
        reason = esc(result.fallback_reason or "Automatic keyword fallback was used.")
        mode_banner = (
            '<div style="margin-top:12px;padding:10px 12px;background:#fef3c7;'
            'border-left:4px solid #d97706;border-radius:4px;font-size:13px;color:#92400e;">'
            f"<strong>Keyword Fallback Mode:</strong> {reason}</div>"
        )

    sections_html: list[str] = []
    if not result.selected_papers:
        sections_html.append(
            '<div style="padding:20px;background:#f8fafc;border-radius:8px;'
            'color:#475569;font-size:14px;text-align:center;">'
            "Quiet week — no new papers matched your research interests across the tracked journals."
            "</div>"
        )
    else:
        for discipline, items in _group_by_discipline(result.selected_papers, discipline_order):
            cards: list[str] = []
            for item in items:
                p = item.paper
                advance_pill = (
                    '<span style="display:inline-block;background:#dbeafe;color:#1d4ed8;'
                    'font-size:11px;font-weight:600;padding:2px 8px;border-radius:999px;'
                    'margin-left:6px;">Advance Article</span>'
                    if p.is_advance
                    else ""
                )
                score_color = "#15803d" if item.relevance_score >= 8 else "#0369a1"
                score_bg = "#dcfce7" if item.relevance_score >= 8 else "#e0f2fe"
                score_pill = (
                    f'<span style="display:inline-block;background:{score_bg};color:{score_color};'
                    'font-size:11px;font-weight:700;padding:2px 8px;border-radius:999px;'
                    f'margin-left:6px;">{item.relevance_score}/10</span>'
                )
                method_pills = "".join(
                    '<span style="display:inline-block;background:#ede9fe;color:#5b21b6;'
                    'font-size:11px;font-weight:600;padding:2px 8px;border-radius:4px;'
                    'margin:4px 6px 0 0;">'
                    f"Method: {esc(m)}</span>"
                    for m in item.methodologies
                )
                topic_pills = "".join(
                    '<span style="display:inline-block;background:#f1f5f9;color:#334155;'
                    'font-size:11px;padding:2px 8px;border-radius:4px;margin:4px 6px 0 0;">'
                    f"{esc(t)}</span>"
                    for t in item.matched_topics
                )
                all_pills = f"{method_pills}{topic_pills}"
                oa_link = (
                    f' &nbsp;·&nbsp; <a href="{esc(p.oa_url)}" style="color:#0284c7;'
                    'text-decoration:none;font-weight:600;">Open Access PDF</a>'
                    if p.oa_url
                    else ""
                )
                summary_p = (
                    f'<p style="margin:10px 0 6px 0;font-size:14px;line-height:1.55;color:#1e293b;">'
                    f"{esc(item.summary)}</p>"
                    if item.summary
                    else ""
                )
                why_p = (
                    f'<p style="margin:4px 0 0 0;font-size:13px;line-height:1.5;color:#475569;">'
                    f'<strong>Why it matters:</strong> {esc(item.why_it_matters)}</p>'
                    if item.why_it_matters
                    else ""
                )
                author_items, total_authors = p.displayed_authors_with_affiliations()
                if not author_items:
                    authors_html = "Unknown authors"
                else:
                    parts: list[str] = []
                    for author_name, aff in author_items:
                        if aff:
                            parts.append(
                                f'<span style="color:#334155;">{esc(author_name)}</span> '
                                f'<span style="color:#64748b;">({esc(aff)})</span>'
                            )
                        else:
                            parts.append(
                                f'<span style="color:#334155;">{esc(author_name)}</span>'
                            )
                    authors_html = ", ".join(parts)
                    if total_authors > 4:
                        authors_html += f" et al. ({total_authors} authors)"
                cards.append(
                    '<div style="border:1px solid #e2e8f0;border-radius:8px;padding:16px 18px;'
                    'margin-bottom:14px;background:#ffffff;">'
                    '<div style="font-size:12px;color:#64748b;margin-bottom:6px;">'
                    f'<strong style="color:#0f172a;">{esc(p.journal_name)}</strong>'
                    f"{advance_pill}{score_pill}"
                    "</div>"
                    '<div style="font-size:16px;font-weight:700;line-height:1.35;margin-bottom:4px;">'
                    f'<a href="{esc(p.url)}" style="color:#0f172a;text-decoration:none;">'
                    f"{esc(p.title)}</a></div>"
                    f'<div style="font-size:12px;line-height:1.45;color:#64748b;">{authors_html} '
                    f'· {esc(p.published_date)}{oa_link}</div>'
                    f'<div style="margin-top:4px;">{all_pills}</div>'
                    f"{summary_p}{why_p}"
                    "</div>"
                )

            sections_html.append(
                f'<h2 style="font-size:17px;color:#0f172a;border-bottom:2px solid #e2e8f0;'
                f'padding-bottom:6px;margin:26px 0 14px 0;">{esc(discipline)} '
                f'<span style="font-weight:400;color:#64748b;font-size:14px;">({len(items)})</span></h2>'
                + "".join(cards)
            )

    warnings_html = ""
    if result.warnings:
        warn_items = "".join(f"<li>{esc(w)}</li>" for w in result.warnings)
        warnings_html = (
            '<div style="margin-top:24px;padding:12px 16px;background:#fff7ed;'
            'border:1px solid #fed7aa;border-radius:6px;font-size:12px;color:#9a3412;">'
            f'<strong>Fetch warnings:</strong><ul style="margin:6px 0 0 18px;padding:0;">{warn_items}</ul>'
            "</div>"
        )

    journals_recap_html = ""
    if result.journals:
        recap_rows: list[str] = []
        for discipline, items in _group_journals_by_discipline(result.journals, discipline_order):
            labels = " · ".join(esc(_format_journal_label(j)) for j in items)
            recap_rows.append(
                '<div style="margin-bottom:6px;line-height:1.45;">'
                f'<strong style="color:#334155;">{esc(discipline)}:</strong> '
                f'<span style="color:#64748b;">{labels}</span></div>'
            )
        journals_recap_html = (
            '<div style="margin-top:26px;padding:14px 18px;background:#f8fafc;'
            'border:1px solid #e2e8f0;border-radius:8px;font-size:12px;">'
            f'<div style="font-weight:700;color:#0f172a;margin-bottom:8px;">'
            f'Included Journals Recap ({len(result.journals)})</div>'
            + "".join(recap_rows)
            + "</div>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"></head>
<body style="margin:0;padding:0;background:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;">
  <div style="max-width:720px;margin:24px auto;background:#ffffff;border-radius:10px;padding:28px 32px;box-shadow:0 1px 3px rgba(15,23,42,0.08);">
    <div style="border-bottom:1px solid #e2e8f0;padding-bottom:16px;">
      <div style="font-size:12px;font-weight:700;letter-spacing:0.06em;text-transform:uppercase;color:#2563eb;">Weekly Academic Digest</div>
      <h1 style="margin:6px 0 6px 0;font-size:22px;color:#0f172a;">Monday Paper Compilation — {esc(result.run_date)}</h1>
      <div style="font-size:13px;color:#475569;">
        Scanned <strong>{result.total_journals}</strong> journals (last {result.lookback_days} days):
        <strong>{result.total_fetched}</strong> fetched ·
        <strong>{result.total_new_candidates}</strong> new candidates ·
        <strong>{len(result.selected_papers)}</strong> selected
      </div>
      {mode_banner}
    </div>
    {"".join(sections_html)}
    {warnings_html}
    {journals_recap_html}
    <div style="margin-top:20px;padding-top:14px;border-top:1px solid #e2e8f0;font-size:12px;color:#94a3b8;text-align:center;">
      Automated via GitHub Actions · Crossref &amp; OpenAlex · Edit <code>config.yaml</code> in your repo to customize journals or topics.
    </div>
  </div>
</body>
</html>
"""
