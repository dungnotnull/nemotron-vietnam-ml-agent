"""
Research paper crawler for nemotron-vietnam-ml.
Sources: ArXiv cs.CL + cs.LG, Semantic Scholar graph API.
Updates SECOND-KNOWLEDGE-BRAIN.md weekly via APScheduler.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

ARXIV_CATEGORIES = ["cs.CL", "cs.LG"]
ARXIV_BASE = "http://export.arxiv.org/api/query"
S2_BASE = "https://api.semanticscholar.org/graph/v1/paper/search"

ARXIV_QUERIES = [
    "Vietnamese NLP persona language model",
    "cultural bias large language models Asian",
    "text style transfer low-resource Vietnamese",
    "Vietnamese sentiment analysis cultural context",
    "AI-generated text detection authenticity Vietnamese",
]

S2_QUERIES = [
    "Vietnamese natural language processing 2024",
    "persona modeling dialogue systems cultural",
    "style transfer Vietnamese text generation",
    "cultural bias NLP audit benchmark",
    "Vietnamese sentiment multi-label classification",
]

DOMAIN_KEYWORDS = [
    "vietnamese",
    "tiếng việt",
    "persona",
    "cultural bias",
    "style transfer",
    "sentiment analysis",
    "authenticity",
    "phobert",
    "vit5",
    "low-resource",
    "indic",
    "southeast asian",
    "multilingual",
    "cross-cultural",
    "cultural nlp",
]

BRAIN_FILE = Path("SECOND-KNOWLEDGE-BRAIN.md")
LOG_SECTION = "## Knowledge Update Log"


@dataclass
class PaperEntry:
    title: str
    authors: str
    year: int
    venue: str
    url: str
    abstract: str
    key_finding: str
    relevance: str
    score: float = 0.0


class KnowledgeUpdater:
    def __init__(self, memory=None, brain_file: str = str(BRAIN_FILE)):
        self._memory = memory
        self._brain_file = Path(brain_file)

    async def run_update(self) -> dict:
        papers: list[PaperEntry] = []

        for query in ARXIV_QUERIES:
            with contextlib.suppress(Exception):
                papers.extend(self._fetch_arxiv(query, max_results=15))

        for query in S2_QUERIES:
            with contextlib.suppress(Exception):
                papers.extend(self._fetch_s2(query, max_results=10))

        papers = self._deduplicate(papers)
        papers = self._score_papers(papers)
        papers = sorted(papers, key=lambda p: -p.score)[:25]

        new_count = self._append_to_brain(papers)
        self._log_update(new_count)

        return {
            "new_papers_added": new_count,
            "total_fetched": len(papers),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "next_run": "Sunday 02:00",
        }

    def _fetch_arxiv(self, query: str, max_results: int = 15) -> list[PaperEntry]:
        params = urllib.parse.urlencode(
            {
                "search_query": f"all:{query}+cat:cs.CL+OR+cat:cs.LG",
                "max_results": max_results,
                "sortBy": "submittedDate",
                "sortOrder": "descending",
            }
        )
        url = f"{ARXIV_BASE}?{params}"
        with urllib.request.urlopen(url, timeout=20) as resp:
            content = resp.read().decode("utf-8")

        ns = {"atom": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(content)
        papers = []
        for entry in root.findall("atom:entry", ns):
            title = entry.findtext("atom:title", "", ns).strip().replace("\n", " ")
            abstract = entry.findtext("atom:summary", "", ns).strip()[:512]
            authors = ", ".join(
                a.findtext("atom:name", "", ns) for a in entry.findall("atom:author", ns)
            )[:100]
            url_el = entry.find("atom:id", ns)
            paper_url = url_el.text.strip() if url_el is not None else ""
            published = entry.findtext("atom:published", "", ns)
            year = int(published[:4]) if published else datetime.now(timezone.utc).year

            papers.append(
                PaperEntry(
                    title=title,
                    authors=authors,
                    year=year,
                    venue="arXiv",
                    url=paper_url,
                    abstract=abstract,
                    key_finding=abstract[:200],
                    relevance="Vietnamese NLP / Cultural AI",
                )
            )
        return papers

    def _fetch_s2(self, query: str, max_results: int = 10) -> list[PaperEntry]:
        params = urllib.parse.urlencode(
            {
                "query": query,
                "limit": max_results,
                "fields": "title,authors,year,venue,abstract,externalIds",
            }
        )
        url = f"{S2_BASE}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "NemotronResearchAgent/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read())

        papers = []
        for item in data.get("data", []):
            title = item.get("title", "")
            authors = ", ".join(a.get("name", "") for a in item.get("authors", []))[:100]
            year = item.get("year") or datetime.now(timezone.utc).year
            venue = item.get("venue", "Unknown")
            abstract = (item.get("abstract") or "")[:512]
            ext_ids = item.get("externalIds", {})
            arxiv_id = ext_ids.get("ArXiv", "")
            paper_url = (
                f"https://arxiv.org/abs/{arxiv_id}"
                if arxiv_id
                else f"https://www.semanticscholar.org/paper/{item.get('paperId', '')}"
            )
            papers.append(
                PaperEntry(
                    title=title,
                    authors=authors,
                    year=year,
                    venue=venue,
                    url=paper_url,
                    abstract=abstract,
                    key_finding=abstract[:200],
                    relevance="Vietnamese NLP research",
                )
            )
        return papers

    def _deduplicate(self, papers: list[PaperEntry]) -> list[PaperEntry]:
        seen: set[str] = set()
        unique: list[PaperEntry] = []
        if self._memory:
            seen = self._memory.get_known_paper_hashes()
        for p in papers:
            h = hashlib.sha256(p.url.encode()).hexdigest()
            if h not in seen:
                seen.add(h)
                unique.append(p)
        return unique

    def _score_papers(self, papers: list[PaperEntry]) -> list[PaperEntry]:
        cutoff = datetime.now(timezone.utc) - timedelta(days=90)
        for p in papers:
            pub_date = datetime(p.year, 1, 1)
            recency = 1.0 if pub_date >= cutoff else max(0.0, 1.0 - (cutoff - pub_date).days / 365)
            text = (p.title + " " + p.abstract).lower()
            hits = sum(1 for kw in DOMAIN_KEYWORDS if kw in text)
            relevance = min(1.0, hits * 0.12)
            p.score = 0.6 * recency + 0.4 * relevance
        return papers

    def _append_to_brain(self, papers: list[PaperEntry]) -> int:
        if not self._brain_file.exists():
            return 0
        content = self._brain_file.read_text(encoding="utf-8")
        table_header = "| Title | Authors | Year | Venue | Link | Key Finding | Relevance |"
        new_count = 0

        rows_to_add: list[str] = []
        for p in papers:
            if not p.url or not p.title:
                continue
            if self._memory:
                if self._memory.is_known_paper(p.url):
                    continue
                self._memory.mark_paper_known(p.url, p.title)
            row = (
                f"| {p.title[:60]} | {p.authors[:40]} | {p.year} | {p.venue[:20]} "
                f"| {p.url} | {p.key_finding[:80]} | {p.relevance} |"
            )
            rows_to_add.append(row)
            new_count += 1

        if rows_to_add:
            if table_header in content:
                insert_pos = content.find(table_header)
                separator_end = content.find("\n", insert_pos + len(table_header) + 1)
                if separator_end > 0:
                    insert_at = separator_end + 1
                    content = (
                        content[:insert_at] + "\n".join(rows_to_add) + "\n" + content[insert_at:]
                    )
            else:
                content += "\n\n" + table_header + "\n|---|---|---|---|---|---|---|\n"
                content += "\n".join(rows_to_add) + "\n"

            self._brain_file.write_text(content, encoding="utf-8")

        return new_count

    def _log_update(self, new_count: int) -> None:
        if not self._brain_file.exists():
            return
        content = self._brain_file.read_text(encoding="utf-8")
        entry = (
            f"| {datetime.now(timezone.utc).strftime('%Y-%m-%d')} "
            f"| ArXiv cs.CL+cs.LG + Semantic Scholar "
            f"| {new_count} "
            f"| Vietnamese NLP, cultural bias, style transfer, sentiment, authenticity |"
        )
        if LOG_SECTION in content:
            pos = content.find(LOG_SECTION)
            table_start = content.find("|", pos)
            if table_start > 0:
                sep_end = content.find("\n", content.find("\n", table_start) + 1)
                content = content[: sep_end + 1] + entry + "\n" + content[sep_end + 1 :]
        else:
            content += f"\n\n{LOG_SECTION}\n\n| Date | Source | Papers Added | Key Topics |\n|------|--------|-------------|------------|\n{entry}\n"
        self._brain_file.write_text(content, encoding="utf-8")

    def start_scheduled(self) -> None:
        try:
            import asyncio

            from apscheduler.schedulers.background import BackgroundScheduler
            from apscheduler.triggers.cron import CronTrigger

            scheduler = BackgroundScheduler()
            scheduler.add_job(
                lambda: asyncio.run(self.run_update()),
                CronTrigger(day_of_week="sun", hour=2, minute=0),
                id="knowledge_update",
                replace_existing=True,
            )
            scheduler.start()
        except ImportError:
            pass


if __name__ == "__main__":
    import asyncio

    updater = KnowledgeUpdater()
    result = asyncio.run(updater.run_update())
    print(json.dumps(result, indent=2))
