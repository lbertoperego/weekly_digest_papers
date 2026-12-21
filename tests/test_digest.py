from __future__ import annotations

import re
import tempfile
import unittest
from datetime import date
from pathlib import Path

from src.fetcher import (
    clean_abstract,
    extract_authors_and_affiliations,
    is_advance_article,
    is_complete_research_paper,
    is_excluded_title,
    merge_openalex_authorships,
    parse_crossref_date,
    reconstruct_openalex_abstract,
    should_keep_high_volume_paper,
)
from src.formatter import build_subject, render_html, render_markdown
from src.main import load_config, parse_journals
from src.models import DigestResult, Journal, Paper, ReviewedPaper
from src.state import load_seen_dois, normalize_doi, save_seen_dois
from src.summarizer import infer_methodologies_from_abstract, summarize_with_keywords


class TestConfig(unittest.TestCase):
    def test_default_config_is_valid(self) -> None:
        config_path = Path(__file__).resolve().parent.parent / "config.yaml"
        cfg = load_config(config_path)
        journals, discipline_order = parse_journals(cfg)

        self.assertEqual(len(journals), 27)
        names = {j.name for j in journals}
        self.assertIn("Public Administration", names)
        self.assertIn("Journal of Public Economics", names)
        self.assertIn("Organization Science", names)
        self.assertIn("Nature Human Behaviour", names)
        self.assertNotIn("Organization Studies", names)
        self.assertEqual(
            discipline_order,
            [
                "Public Administration",
                "Policy",
                "Political Science",
                "Economics",
                "Management",
                "General Science",
            ],
        )

        issn_re = re.compile(r"^\d{4}-\d{3}[\dX]$")
        for j in journals:
            self.assertTrue(j.issns, f"Missing ISSNs for {j.name}")
            for issn in j.issns:
                self.assertRegex(issn, issn_re, f"Malformed ISSN {issn} for {j.name}")

        for pattern in cfg["interests"]["exclude_title_patterns"]:
            re.compile(pattern, re.IGNORECASE)

        self.assertEqual(len(cfg["interests"]["topics"]), 10)
        self.assertEqual(
            cfg["interests"]["methodologies"],
            [
                "Survey Experiment",
                "Field Experiment",
                "Quasi/Natural Experiment",
                "Descriptive",
                "Qualitative",
                "Computational Methods",
            ],
        )


class TestFetcherHelpers(unittest.TestCase):
    def test_clean_abstract_strips_jats_and_prefix(self) -> None:
        raw = "<jats:title>Abstract</jats:title><jats:p>We study &amp; measure <i>patronage</i>.</jats:p>"
        self.assertEqual(clean_abstract(raw), "We study & measure patronage.")

    def test_reconstruct_openalex_abstract(self) -> None:
        inv = {"Bureaucratic": [0], "capacity": [1], "improves": [2], "capacity.": [4], "reform": [3]}
        self.assertEqual(
            reconstruct_openalex_abstract(inv),
            "Bureaucratic capacity improves reform capacity.",
        )

    def test_parse_crossref_date_variants(self) -> None:
        self.assertEqual(parse_crossref_date({"date-parts": [[2026, 12, 18]]}), date(2026, 12, 18))
        self.assertEqual(parse_crossref_date({"date-parts": [[2026, 12]]}), date(2026, 12, 1))
        self.assertIsNone(parse_crossref_date(None))

    def test_is_advance_article_detection(self) -> None:
        advance_item = {
            "published-online": {"date-parts": [[2026, 12, 19]]},
        }
        issue_item = {
            "published-online": {"date-parts": [[2026, 6, 10]]},
            "published-print": {"date-parts": [[2026, 12, 1]]},
            "issue": "4",
            "page": "512-530",
        }
        self.assertTrue(is_advance_article(advance_item))
        self.assertFalse(is_advance_article(issue_item))

    def test_is_excluded_title(self) -> None:
        patterns = [re.compile(r"^erratum\b", re.IGNORECASE), re.compile(r"^book review", re.IGNORECASE)]
        self.assertTrue(is_excluded_title("Erratum: Performance Pay in Agencies", patterns))
        self.assertTrue(is_excluded_title("Book Review: Bureaucracy Today", patterns))
        self.assertFalse(is_excluded_title("AI Adoption and Bureaucratic Discretion", patterns))

    def test_extract_and_merge_author_affiliations(self) -> None:
        raw_authors = [
            {
                "given": "Victor",
                "family": "Lapuente Gine",
                "affiliation": [
                    {"name": "Department of Political Science, University of Gothenburg, Sweden"}
                ],
            },
            {
                "given": "Kohei",
                "family": "Suzuki",
                "affiliation": [],
            },
        ]
        names, affs = extract_authors_and_affiliations(raw_authors)
        self.assertEqual(names, ["Victor Lapuente Gine", "Kohei Suzuki"])
        self.assertIn("University of Gothenburg", affs["Victor Lapuente Gine"])
        self.assertNotIn("Kohei Suzuki", affs)

        paper = Paper(
            doi="10.1093/jopart/muag039",
            title="Merit and the Tyranny of Friends",
            authors=names,
            author_affiliations=affs,
            journal_name="Journal of Public Administration Research and Theory",
            journal_short_name="JPART",
            discipline="Public Administration",
            published_date="2026-12-17",
            url="https://doi.org/10.1093/jopart/muag039",
        )
        merge_openalex_authorships(
            paper,
            [
                {
                    "author": {"display_name": "Victor Lapuente"},
                    "institutions": [{"display_name": "University of Gothenburg"}],
                    "raw_affiliation_strings": [],
                },
                {
                    "author": {"display_name": "Kohei Suzuki"},
                    "institutions": [{"display_name": "Leiden University"}],
                    "raw_affiliation_strings": [],
                },
            ],
        )
        # Canonical OpenAlex display_name replaces verbose raw Crossref string and fills missing ones.
        self.assertEqual(paper.author_affiliations["Victor Lapuente Gine"], "University of Gothenburg")
        self.assertEqual(paper.author_affiliations["Kohei Suzuki"], "Leiden University")
        self.assertEqual(
            paper.authors_display,
            "Victor Lapuente Gine (University of Gothenburg), Kohei Suzuki (Leiden University)",
        )

    def test_editorial_and_non_research_filter(self) -> None:
        editorial_oa = Paper(
            doi="10.1126/ed1",
            title="Science is more than the answer",
            authors=["H. Holden Thorp"],
            journal_name="Science",
            journal_short_name="Science",
            discipline="General Science",
            published_date="2026-12-17",
            url="https://doi.org/10.1126/ed1",
            openalex_type="editorial",
            high_volume_journal=True,
        )
        editor_in_chief = Paper(
            doi="10.1126/ed2",
            title="Reflections on AI in Science",
            authors=["H. Holden Thorp"],
            author_affiliations={"H. Holden Thorp": "H. Holden Thorp is Editor-in-Chief of the Science journals"},
            journal_name="Science",
            journal_short_name="Science",
            discipline="General Science",
            published_date="2026-12-17",
            url="https://doi.org/10.1126/ed2",
            high_volume_journal=True,
        )
        short_perspective = Paper(
            doi="10.1126/ed3",
            title="Rise of the AI zombies",
            authors=["Ned Block"],
            journal_name="Science",
            journal_short_name="Science",
            discipline="General Science",
            published_date="2026-12-17",
            url="https://doi.org/10.1126/ed3",
            abstract="Artificial intelligence agents may be smart, but that does not mean they are conscious.",
            high_volume_journal=True,
        )
        full_research = Paper(
            doi="10.1093/jopart/muag039",
            title="Merit and the Tyranny of Friends",
            authors=["Victor Lapuente Gine"],
            journal_name="Journal of Public Administration Research and Theory",
            journal_short_name="JPART",
            discipline="Public Administration",
            published_date="2026-12-17",
            url="https://doi.org/10.1093/jopart/muag039",
            abstract="We address this gap with a conjoint survey experiment with 9,381 local civil servants.",
            openalex_type="article",
        )
        self.assertFalse(is_complete_research_paper(editorial_oa))
        self.assertFalse(is_complete_research_paper(editor_in_chief))
        self.assertFalse(is_complete_research_paper(short_perspective))
        self.assertTrue(is_complete_research_paper(full_research))

    def test_infer_methodologies_from_abstract_only(self) -> None:
        self.assertEqual(infer_methodologies_from_abstract(""), [])
        self.assertIn(
            "Survey Experiment",
            infer_methodologies_from_abstract("We field a conjoint survey experiment with 9,381 civil servants."),
        )
        self.assertIn(
            "Field Experiment",
            infer_methodologies_from_abstract("We run a randomized controlled trial across 200 municipalities."),
        )
        self.assertIn(
            "Quasi/Natural Experiment",
            infer_methodologies_from_abstract("Using a difference-in-differences and regression discontinuity design."),
        )
        self.assertIn(
            "Qualitative",
            infer_methodologies_from_abstract("Using qualitative data from a case study and 40 interviews."),
        )
        self.assertIn(
            "Computational Methods",
            infer_methodologies_from_abstract("Applying a convolutional neural network and computer vision to imagery."),
        )
        self.assertIn(
            "Descriptive",
            infer_methodologies_from_abstract("Through a systematic review of 89 observational studies."),
        )

    def test_high_volume_prefilter(self) -> None:
        bio_paper = Paper(
            doi="10.1038/bio1",
            title="Cryo-EM structure of a mitochondrial enzyme",
            authors=["A. Researcher"],
            journal_name="Nature",
            journal_short_name="Nature",
            discipline="General Science",
            published_date="2026-12-18",
            url="https://doi.org/10.1038/bio1",
            abstract="Structural insights into enzymatic catalysis in yeast cells.",
            openalex_domain="Life Sciences",
            openalex_field="Biochemistry, Genetics and Molecular Biology",
            high_volume_journal=True,
        )
        ai_paper = Paper(
            doi="10.1038/ai1",
            title="Large language models in public administration decision-making",
            authors=["B. Scholar"],
            journal_name="Nature",
            journal_short_name="Nature",
            discipline="General Science",
            published_date="2026-12-18",
            url="https://doi.org/10.1038/ai1",
            abstract="Evidence on algorithmic governance and bureaucratic discretion.",
            openalex_domain="Physical Sciences",
            openalex_field="Computer Science",
            high_volume_journal=True,
        )
        fresh_unindexed = Paper(
            doi="10.1126/fresh1",
            title="New empirical evidence on institutional design",
            authors=["C. Author"],
            journal_name="Science",
            journal_short_name="Science",
            discipline="General Science",
            published_date="2026-12-20",
            url="https://doi.org/10.1126/fresh1",
            high_volume_journal=True,
        )
        keywords = ["artificial intelligence", "bureaucracy", "patronage"]
        self.assertFalse(should_keep_high_volume_paper(bio_paper, keywords))
        self.assertTrue(should_keep_high_volume_paper(ai_paper, keywords))
        self.assertTrue(should_keep_high_volume_paper(fresh_unindexed, keywords))


class TestStateAndSummarizer(unittest.TestCase):
    def test_seen_dois_persistence_and_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_file = Path(tmp) / "seen_dois.json"
            initial = {
                "10.1093/old": "2024-01-01",
                "https://doi.org/10.1093/RECENT": "2026-12-10",
            }
            save_seen_dois(
                path=state_file,
                seen=initial,
                new_dois=["DOI:10.1093/NEW-PAPER"],
                today=date(2026, 12, 21),
                retention_days=365,
            )
            loaded = load_seen_dois(state_file)
            self.assertNotIn("10.1093/old", loaded)
            self.assertIn("10.1093/recent", loaded)
            self.assertEqual(loaded["10.1093/new-paper"], "2026-12-21")
            self.assertEqual(normalize_doi("https://doi.org/10.1/ABC"), "10.1/abc")

    def test_keyword_fallback_ranking_and_rendering(self) -> None:
        p1 = Paper(
            doi="10.1093/jpart/1",
            title="Patronage, Bureaucratic Selection, and Administrative Capacity",
            authors=["Jane Doe", "John Smith"],
            author_affiliations={
                "Jane Doe": "Oxford University",
                "John Smith": "LSE",
            },
            journal_name="Journal of Public Administration Research and Theory",
            journal_short_name="JPART",
            discipline="Public Administration",
            published_date="2026-12-19",
            url="https://doi.org/10.1093/jpart/1",
            abstract="We evaluate civil service reform using a conjoint survey experiment on bureaucratic selection.",
            is_advance=True,
            oa_url="https://example.org/paper1.pdf",
        )
        p2 = Paper(
            doi="10.1000/unrelated",
            title="Monetary Transmission in Open Economies",
            authors=["E. Economist"],
            journal_name="American Economic Review",
            journal_short_name="AER",
            discipline="Economics",
            published_date="2026-12-19",
            url="https://doi.org/10.1000/unrelated",
            abstract="Exchange rate dynamics under inflation targeting regimes.",
        )

        selected = summarize_with_keywords(
            papers=[p1, p2],
            keywords=["patronage", "bureaucratic selection", "administrative capacity", "civil service reform"],
            topics=["Patronage", "Bureaucratic Selection"],
        )
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].paper.doi, p1.doi)
        self.assertIn("Survey Experiment", selected[0].methodologies)

        sample_journals = [
            Journal(
                discipline="Public Administration",
                name="Journal of Public Administration Research and Theory",
                short_name="JPART",
                issns=["1053-1858"],
            ),
            Journal(
                discipline="Economics",
                name="Journal of Public Economics",
                short_name="JPubE",
                issns=["0047-2727"],
            ),
        ]
        result = DigestResult(
            run_date="2026-12-21",
            lookback_days=10,
            total_journals=len(sample_journals),
            total_fetched=2,
            total_new_candidates=2,
            selected_papers=selected,
            journals=sample_journals,
            mode="keyword_fallback",
            fallback_reason="Test fallback",
        )
        subject = build_subject(result)
        md = render_markdown(result)
        html_doc = render_html(result)

        self.assertIn("1 relevant paper", subject)
        self.assertIn("Advance Article", md)
        self.assertIn("Jane Doe (Oxford University)", md)
        self.assertIn("*Methodology:* Survey Experiment", md)
        self.assertIn("### Included Journals (2)", md)
        self.assertIn("Journal of Public Economics (JPubE)", md)
        self.assertNotIn("This Week at a Glance", md)
        self.assertIn("Advance Article", html_doc)
        self.assertIn("(Oxford University)", html_doc)
        self.assertIn("Method: Survey Experiment", html_doc)
        self.assertIn("Included Journals Recap (2)", html_doc)
        self.assertIn("Journal of Public Economics (JPubE)", html_doc)
        self.assertNotIn("This Week at a Glance", html_doc)
        self.assertIn("Open Access PDF", html_doc)
        self.assertIn("Public Administration", html_doc)


if __name__ == "__main__":
    unittest.main()
