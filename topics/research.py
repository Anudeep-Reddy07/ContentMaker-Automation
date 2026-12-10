"""Permitted evidence retrieval and conservative independent-source verification."""

import asyncio
import re
import unicodedata
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import trafilatura
from bs4 import BeautifulSoup

from media.downloader import SafeDownloader
from topics.discovery import WIKI
from topics.llm import Deferred
from topics.models import (
    Claim,
    EvidenceReview,
    Research,
    ResearchDraft,
    Source,
    identity,
    normalize,
)


class Retriever:
    def __init__(self, client, settings, core_settings):
        self.client, self.settings = client, settings
        self.guard = SafeDownloader(
            core_settings, client=client, temp_dir=Path("data/research_tmp")
        )
        self.robots = {}
        self.agent = core_settings.app.user_agent

    def publisher(self, url):
        host = (urlsplit(url).hostname or "").lower()
        matches = [
            domain
            for domain in self.settings.publishers
            if host == domain or host.endswith("." + domain)
        ]
        domain = max(matches, key=len) if matches else None
        return self.settings.publishers[domain] if domain else None

    async def bounded_get(self, url):
        await self.guard.validate_url(url)
        async with self.client.stream("GET", url, timeout=25, follow_redirects=False) as response:
            chunks, size = [], 0
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > 2_000_000:
                    raise Deferred("research document exceeds size limit")
                chunks.append(chunk)
            return (
                response.status_code,
                response.headers,
                b"".join(chunks).decode("utf-8", errors="replace"),
            )

    async def permitted(self, url):
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self.robots:
            code, _, text = await self.bounded_get(origin + "/robots.txt")
            parser = RobotFileParser()
            if code in {404, 410}:
                parser.parse([])
            elif code == 200:
                parser.parse(text.splitlines())
            else:
                raise Deferred("robots unavailable or access restricted")
            self.robots[origin] = parser
        parser = self.robots[origin]
        if not parser.can_fetch(self.agent, url):
            raise Deferred("robots disallows research page")
        delay = parser.crawl_delay(self.agent) or 1
        if delay > 20:
            raise Deferred("site crawl delay exceeds research budget")
        await asyncio.sleep(delay)

    async def retrieve(self, url):
        for _ in range(6):
            await self.guard.validate_url(url)
            await self.permitted(url)
            code, headers, html = await self.bounded_get(url)
            if code in {301, 302, 303, 307, 308}:
                url = urljoin(url, headers["location"])
                continue
            if code != 200 or "html" not in headers.get("content-type", ""):
                raise Deferred("research page inaccessible or not HTML")
            soup = BeautifulSoup(html, "html.parser")
            # Do not use partial paywall previews as complete evidence.
            if re.search(
                r'"isAccessibleForFree"\s*:\s*(?:false|"false")', html, re.I
            ) or soup.select('[class*="paywall"], [id*="paywall"]'):
                raise Deferred("paywalled evidence")
            extracted = trafilatura.bare_extraction(
                html,
                url=url,
                include_comments=False,
                include_tables=False,
                favor_precision=True,
                with_metadata=True,
            )
            if not extracted or not extracted.text or len(extracted.text) < 160:
                raise Deferred("insufficient extracted evidence")
            canonical = soup.find("link", rel="canonical")
            links = list(
                dict.fromkeys(
                    urljoin(url, a["href"]).split("#")[0]
                    for a in soup.select("a[href]")
                    if a["href"].startswith(("http", "/"))
                )
            )
            publisher = self.publisher(url)
            return Source(
                url=url,
                title=extracted.title or "",
                text=extracted.text[:16000],
                publisher=publisher or (urlsplit(url).hostname or ""),
                credible=bool(publisher),
                publication_date=extracted.date,
                canonical_url=urljoin(url, canonical["href"])
                if canonical and canonical.get("href")
                else url,
                links=links,
                author=extracted.author,
            )
        raise Deferred("too many research redirects")

    async def links(self, topic):
        urls = [topic.source_url]
        # Supported Wikipedia search and extlinks APIs, not scraped search results.
        for params in [
            dict(titles=topic.primary_subject),
            dict(generator="search", gsrsearch=topic.primary_subject, gsrlimit=3),
        ]:
            try:
                response = await self.client.get(
                    WIKI,
                    params=dict(
                        action="query",
                        format="json",
                        formatversion=2,
                        prop="extlinks",
                        ellimit=40,
                        **params,
                    ),
                    timeout=25,
                )
                response.raise_for_status()
                for page in response.json().get("query", {}).get("pages", []):
                    urls.extend(link["url"] for link in page.get("extlinks", []))
            except Exception:
                continue
        return list(dict.fromkeys(u for u in urls if self.publisher(u) or u == topic.source_url))


def copied(a, b):
    if a.publisher == b.publisher or a.canonical_url == b.canonical_url:
        return True
    # Attribution links and shared authors conservatively collapse syndicated reporting.
    if a.url in b.links or b.url in a.links or (a.author and a.author == b.author):
        return True
    # Two articles reporting the same paper are not independent evidence.
    shared_dois = {u.lower().rstrip("/") for u in a.links if "doi.org/" in u} & {
        u.lower().rstrip("/") for u in b.links if "doi.org/" in u
    }
    if shared_dois:
        return True

    def shingles(text):
        words = normalize(text).split()
        return {" ".join(words[i : i + 8]) for i in range(max(0, len(words) - 7))}

    left, right = shingles(a.text), shingles(b.text)
    return bool(left and right and len(left & right) / min(len(left), len(right)) >= 0.2)


def independent_count(sources):
    # Connected components: A copies B copies C is one origin, not two.
    groups = []
    for source in sources:
        merged = [source]
        rest = []
        for group in groups:
            if any(copied(source, member) for member in group):
                merged.extend(group)
            else:
                rest.append(group)
        groups = [*rest, merged]
    return len(groups)


def verify(draft, sources, review):
    def evidence_text(text):
        # Whitespace/Unicode normalization only: changing a sign, decimal or
        # punctuation must not turn a fabricated quotation into a match.
        return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()

    documents = {s.url: s for s in sources}
    claims = []
    for index, item in enumerate(draft.claims):
        support, contrary = [], []
        for kind, citations, allowed, output in [
            ("s", item.supporting, review.supported_pairs, support),
            ("c", item.contradictory, review.contradicted_pairs, contrary),
        ]:
            for j, citation in enumerate(citations):
                doc = documents.get(citation.url)
                if doc is None or evidence_text(citation.excerpt) not in evidence_text(doc.text):
                    raise Deferred("invalid citation URL or excerpt")
                if f"{index}:{kind}:{j}" in allowed:
                    output.append(citation)
        credible = list(
            {c.url: documents[c.url] for c in support if documents[c.url].credible}.values()
        )
        count = independent_count(credible)
        status = (
            "Disputed"
            if contrary
            else "Supported"
            if count >= 2
            else "Partially supported"
            if support
            else "Unverified"
        )
        claims.append(
            Claim(
                **item.model_dump(exclude={"supporting", "contradictory"}),
                supporting=support,
                contradictory=contrary,
                claim_id=identity(item.text),
                verification_status=status,
                confidence="high"
                if status == "Supported"
                else "medium"
                if status == "Partially supported"
                else "low",
                publication_dates={
                    c.url: documents[c.url].publication_date for c in support + contrary
                },
                independent_sources=count,
            )
        )
    return claims


class Researcher:
    def __init__(self, retriever, llm, settings, store):
        self.retriever, self.llm, self.settings, self.store = retriever, llm, settings, store

    async def run(self, topic):
        sources, errors = [], []
        pending = await self.retriever.links(topic)
        visited = set()
        while pending and len(visited) < self.settings.source_limit * 3:
            url = pending.pop(0)
            if url in visited:
                continue
            visited.add(url)
            try:
                source = await self.retriever.retrieve(url)
                if source.url not in {s.url for s in sources}:
                    sources.append(source)
                    # Follow article evidence links as well as Wikipedia references.
                    outbound = [
                        u
                        for u in source.links
                        if self.retriever.publisher(u)
                        and u not in visited
                        and len(urlsplit(u).path) > 2
                    ]
                    pending.extend(outbound)
                    publishers = {s.publisher for s in sources}
                    pending.sort(key=lambda u: self.retriever.publisher(u) in publishers)
            except Exception as exc:
                errors.append(f"{url}: {type(exc).__name__}")
            if len(sources) >= self.settings.source_limit:
                break
        result = Research(
            topic_id=topic.topic_id, sources=sources, claims=[], accepted=False, errors=errors
        )
        self.store.research(result)  # Evidence survives quota exhaustion.
        if independent_count([s for s in sources if s.credible]) < 2:
            return result
        documents = [
            dict(
                url=s.url,
                title=s.title,
                text=s.text[:6000],
                publication_date=s.publication_date,
                publisher=s.publisher,
            )
            for s in sources
        ]
        draft = await self.llm.ask(
            "Extract up to four concise claims for a <=60 second educational story. Mark at least one central claim. Every claim needs exact evidence excerpts. Find contrary evidence, qualify uncertain stories, and never treat speculation as fact.",
            {"topic": topic.model_dump(), "documents": documents},
            ResearchDraft,
        )
        # Reject fabricated references before a second request.
        verify(draft, sources, EvidenceReview(supported_pairs=[], contradicted_pairs=[]))
        pairs = []
        for i, claim in enumerate(draft.claims):
            for kind, citations in [("s", claim.supporting), ("c", claim.contradictory)]:
                for j, citation in enumerate(citations):
                    pairs.append(
                        dict(id=f"{i}:{kind}:{j}", claim=claim.text, citation=citation.model_dump())
                    )
        review = await self.llm.ask(
            "Independently check entailment against the retrieved documents. Return supported_pairs IDs only where the evidence actually establishes the whole claim, including qualifiers. Return contradicted_pairs IDs for evidence that contradicts it. Do not accept mere keyword overlap or speculation.",
            {"pairs": pairs, "documents": documents},
            EvidenceReview,
        )
        result.claims = verify(draft, sources, review)
        central = [c for c in result.claims if c.central]
        result.accepted = bool(central) and all(
            c.verification_status == "Supported" for c in central
        )
        self.store.research(result)
        return result
