from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path


def normalize_doi(doi: str) -> str:
    cleaned = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned.strip()


def load_seen_dois(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {normalize_doi(k): str(v) for k, v in data.items()}
    except (json.JSONDecodeError, OSError):
        pass
    return {}


def save_seen_dois(
    path: Path,
    seen: dict[str, str],
    new_dois: list[str],
    today: date,
    retention_days: int = 365,
) -> dict[str, str]:
    today_str = today.isoformat()
    cutoff = today - timedelta(days=retention_days)

    updated: dict[str, str] = {}
    for doi, seen_str in seen.items():
        try:
            seen_dt = date.fromisoformat(seen_str)
            if seen_dt >= cutoff:
                updated[normalize_doi(doi)] = seen_str
        except ValueError:
            updated[normalize_doi(doi)] = today_str

    for doi in new_dois:
        norm = normalize_doi(doi)
        if norm and norm not in updated:
            updated[norm] = today_str

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(sorted(updated.items())), indent=2) + "\n",
        encoding="utf-8",
    )
    return updated
