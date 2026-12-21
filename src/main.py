from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional for local .env files
    def load_dotenv() -> bool:
        return False

from .fetcher import fetch_all_papers
from .formatter import build_subject, render_html, render_markdown, render_plain_text
from .mailer import send_digest_email
from .models import DigestResult, Journal
from .state import load_seen_dois, save_seen_dois
from .summarizer import review_and_compile

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid config format in {path}")
    return data


def parse_journals(config: dict[str, Any]) -> tuple[list[Journal], list[str]]:
    journals: list[Journal] = []
    discipline_order: list[str] = []
    for entry in config.get("journals", []):
        disc = str(entry["discipline"])
        if disc not in discipline_order:
            discipline_order.append(disc)
        journals.append(
            Journal(
                discipline=disc,
                name=str(entry["name"]),
                short_name=str(entry.get("short_name") or entry["name"]),
                issns=[str(i) for i in entry.get("issns", [])],
                high_volume=bool(entry.get("high_volume", False)),
            )
        )
    return journals, discipline_order


def run(args: argparse.Namespace) -> int:
    load_dotenv()

    repo_root = Path(__file__).resolve().parent.parent
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = repo_root / config_path

    config = load_config(config_path)
    journals, discipline_order = parse_journals(config)
    if not journals:
        logger.error("No journals configured in %s", config_path)
        return 1

    today = date.today()
    lookback_days = (
        args.lookback_days
        if args.lookback_days is not None
        else int(config.get("lookback_days", 10))
    )
    max_age_days = int(config.get("max_age_days", 60))
    contact_email = (
        str(config.get("contact_email") or "").strip()
        or os.getenv("EMAIL_FROM", "").strip()
    )

    interests_cfg = config.get("interests", {})
    profile = str(interests_cfg.get("profile", ""))
    topics = [str(t) for t in interests_cfg.get("topics", [])]
    methodologies = [str(m) for m in interests_cfg.get("methodologies", [])]
    keywords = [str(k) for k in interests_cfg.get("keywords", [])]
    exclude_patterns = [str(p) for p in interests_cfg.get("exclude_title_patterns", [])]

    llm_cfg = config.get("llm", {})
    email_cfg = config.get("email", {})
    archive_cfg = config.get("archive", {})

    state_path = repo_root / "state" / "seen_dois.json"
    seen_dois = load_seen_dois(state_path)

    fetched_papers, warnings = fetch_all_papers(
        journals=journals,
        lookback_days=lookback_days,
        max_age_days=max_age_days,
        exclude_title_patterns=exclude_patterns,
        keywords=keywords,
        contact_email=contact_email,
        today=today,
    )

    new_candidates = [p for p in fetched_papers if p.doi not in seen_dois]
    logger.info(
        "Candidate papers after deduplicating against %d seen DOIs: %d",
        len(seen_dois),
        len(new_candidates),
    )

    selected, mode, model_used, fallback_reason = review_and_compile(
        papers=new_candidates,
        profile=profile,
        topics=topics,
        keywords=keywords,
        methodologies=methodologies or None,
        primary_model=str(llm_cfg.get("model", "gemini-3.8-flash")),
        fallback_models=[str(m) for m in llm_cfg.get("fallback_models", [])],
        github_models_fallback=llm_cfg.get("github_models_fallback", "openai/gpt-4o-mini"),
        min_relevance_score=int(llm_cfg.get("min_relevance_score", 6)),
        max_papers=int(llm_cfg.get("max_papers_in_digest", 20)),
        batch_size=int(llm_cfg.get("batch_size", 35)),
        force_keyword_only=args.keyword_only,
    )

    result = DigestResult(
        run_date=today.isoformat(),
        lookback_days=lookback_days,
        total_journals=len(journals),
        total_fetched=len(fetched_papers),
        total_new_candidates=len(new_candidates),
        selected_papers=selected,
        mode=mode,
        model_used=model_used,
        fallback_reason=fallback_reason,
        warnings=warnings,
    )

    md_output = render_markdown(result, discipline_order)
    html_output = render_html(result, discipline_order)
    plain_output = render_plain_text(result, discipline_order)
    subject = build_subject(
        result, prefix=str(email_cfg.get("subject_prefix", "[Monday Paper Digest]"))
    )

    digests_dir = repo_root / "digests"
    digests_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        preview_md = digests_dir / "preview.md"
        preview_html = digests_dir / "preview.html"
        preview_md.write_text(md_output, encoding="utf-8")
        preview_html.write_text(html_output, encoding="utf-8")
        logger.info("Dry run complete. Preview saved to %s and %s", preview_md, preview_html)
        return 0

    if bool(archive_cfg.get("save_markdown", True)):
        archive_file = digests_dir / f"{today.isoformat()}.md"
        archive_file.write_text(md_output, encoding="utf-8")
        logger.info("Saved Markdown archive to %s", archive_file)

    should_send = bool(selected) or bool(email_cfg.get("send_when_empty", True))
    if not args.no_email and should_send:
        send_digest_email(
            provider=str(email_cfg.get("provider", "gmail")),
            subject=subject,
            plain_text=plain_output,
            html_body=html_output,
        )
    elif args.no_email:
        logger.info("Skipping email delivery (--no-email flag set).")
    else:
        logger.info("No relevant papers found and send_when_empty is false; skipping email.")

    # Mark all newly evaluated candidate DOIs as seen so neither relevant nor irrelevant
    # papers are re-processed next week.
    save_seen_dois(
        path=state_path,
        seen=seen_dois,
        new_dois=[p.doi for p in new_candidates],
        today=today,
        retention_days=int(archive_cfg.get("seen_doi_retention_days", 365)),
    )
    logger.info("Updated %s with %d new DOI(s).", state_path, len(new_candidates))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch newly published academic papers, filter/summarize with Gemini, and email a Monday digest."
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write digests/preview.html and digests/preview.md without emailing or updating state/seen_dois.json.",
    )
    parser.add_argument(
        "--no-email",
        action="store_true",
        help="Save archive and update seen DOIs, but skip sending the email.",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=None,
        help="Override lookback_days from config.yaml.",
    )
    parser.add_argument(
        "--keyword-only",
        action="store_true",
        help="Force keyword-matching fallback mode instead of calling Gemini.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    sys.exit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
