"""Permitted evidence retrieval and conservative independent-source verification."""

import asyncio
import re
import time
import unicodedata
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import trafilatura
from bs4 import BeautifulSoup

from media.downloader import SafeDownloader
from topics.evidence import (
    EvidenceDraft,
    SupportedAngle,
    evidence_blocks,
    explicit_causal_support,
    explicit_population,
    materialize,
    missing_evidence,
)
from topics.http import Wikipedia, failure
from topics.links import article_body, article_url, body_links, excerpt_window, relevance
from topics.llm import Deferred
from topics.models import (
    Claim,
    EvidenceReview,
    Research,
    Source,
    identity,
    normalize,
)
from topics.policy import decide


class Retriever:
    def __init__(self, client, settings, core_settings):
        self.client, self.settings = client, settings
        self.guard = SafeDownloader(
            core_settings, client=client, temp_dir=Path("data/research_tmp")
        )
        self.robots = {}
        self.robots_at = {}
        self.requests = 0
        self.unavailable_hosts = set()
        self.agent = core_settings.app.user_agent
        self.wikipedia = Wikipedia(client)
        self.events = []
        self.index_records = {}
        self.journal_publishers = {}

    def publisher(self, url):
        if url in self.index_records:
            journal = (
                self.index_records[url].get("journalInfo", {}).get("journal", {}).get("title", "")
            )
            return self.journal_publishers.get(journal, journal)
        host = (urlsplit(url).hostname or "").lower()
        matches = [
            domain
            for domain in self.settings.publishers
            if host == domain or host.endswith("." + domain)
        ]
        domain = max(matches, key=len) if matches else None
        return self.settings.publishers[domain] if domain else None

    async def bounded_get(self, url):
        host = urlsplit(url).hostname
        if host in self.unavailable_hosts:
            raise Deferred("provider circuit open: " + str(host))
        for attempt in range(2):
            if self.requests >= self.settings.provider_request_budget:
                raise Deferred("provider request budget exhausted")
            self.requests += 1
            code, headers, text = await self._get_once(url)
            self.events.append(dict(endpoint=url, status=code, kind="retrieval"))
            if code not in {429, 503}:
                if code in {401, 403}:
                    self.unavailable_hosts.add(host)
                return code, headers, text
            try:
                delay = float(headers.get("retry-after", "2"))
            except ValueError:
                delay = 2
            if attempt == 0 and 0 <= delay <= 20:
                await asyncio.sleep(delay)
                continue
            self.unavailable_hosts.add(host)
            return code, headers, text
        raise Deferred("provider retries exhausted")

    async def _get_once(self, url):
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
        if (
            origin in self.robots_at
            and time.monotonic() - self.robots_at[origin] > self.settings.robots_cache_seconds
        ):
            self.robots.pop(origin, None)
        if origin not in self.robots:
            current = origin + "/robots.txt"
            visited = set()
            for _ in range(6):
                if current in visited:
                    raise Deferred("robots redirect loop: " + current)
                visited.add(current)
                code, headers, text = await self.bounded_get(current)
                if code not in {301, 302, 303, 307, 308}:
                    break
                if not headers.get("location"):
                    raise Deferred("robots redirect missing Location: " + current)
                current = urljoin(current, headers["location"])
            else:
                raise Deferred("robots redirect limit exceeded")
            parser = RobotFileParser()
            if code in {404, 410}:
                parser.parse([])
            elif code == 200:
                parser.parse(text.splitlines())
            else:
                raise Deferred(f"robots HTTP {code}: {origin}/robots.txt")
            self.robots[origin] = parser
            self.robots_at[origin] = time.monotonic()
        parser = self.robots[origin]
        if not parser.can_fetch(self.agent, url):
            raise Deferred("robots disallows research page")
        delay = parser.crawl_delay(self.agent) or 1
        if delay > 20:
            raise Deferred("site crawl delay exceeds research budget")
        await asyncio.sleep(delay)

    async def retrieve(self, url):
        if url in self.index_records:
            return await self.retrieve_paper(url)
        if not article_url(url):
            raise Deferred("not an article URL: " + url)
        for _ in range(6):
            await self.guard.validate_url(url)
            await self.permitted(url)
            code, headers, html = await self.bounded_get(url)
            if code in {301, 302, 303, 307, 308}:
                url = urljoin(url, headers["location"])
                continue
            if code != 200 or "html" not in headers.get("content-type", ""):
                raise Deferred(
                    f"research HTTP {code}: {url}; content-type={headers.get('content-type', '')}; {BeautifulSoup(html[:600], 'html.parser').get_text(' ')[:200]}"
                )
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
            links = body_links(html, url)
            publisher = self.publisher(url)
            host = urlsplit(url).hostname or ""
            tier = next(
                (
                    v
                    for domain, v in self.settings.source_tiers.items()
                    if host == domain or host.endswith("." + domain)
                ),
                2 if publisher else 3,
            )
            warnings = []
            if host.endswith("wikipedia.org") and (
                not soup.select("sup.reference") or soup.select(".ambox-content, .ambox-disputed")
            ):
                warnings.append("Wikipedia references missing or material reliability warning")
            return Source(
                url=url,
                title=extracted.title or "",
                text=extracted.text[:16000],
                publisher=publisher or (urlsplit(url).hostname or ""),
                credible=tier <= 2 and not warnings,
                reliability_tier=tier,
                reliability_warnings=warnings,
                primary_document=tier == 1,
                publication_date=extracted.date,
                canonical_url=urljoin(url, canonical["href"])
                if canonical and canonical.get("href")
                else url,
                links=links,
                author=extracted.author,
            )
        raise Deferred("too many research redirects")

    async def links(self, topic):
        urls = [
            "https://en.wikipedia.org/wiki/" + quote(topic.primary_subject.replace(" ", "_")),
            topic.source_url,
        ]
        # Supported Wikipedia search and extlinks APIs, not scraped search results.
        for params in [
            dict(titles=topic.primary_subject),
            dict(generator="search", gsrsearch=topic.primary_subject, gsrlimit=3),
        ]:
            try:
                data = await self.wikipedia.query(
                    action="query", prop="extlinks|info", inprop="url", ellimit=40, **params
                )
                for page in data.get("query", {}).get("pages", []):
                    if page.get("fullurl") and not page.get("missing"):
                        urls.append(page["fullurl"])
                    urls.extend(link["url"] for link in page.get("extlinks", []))
            except Exception as exc:
                self.events.append(failure(exc, "Wikipedia extlinks"))

        return list(
            dict.fromkeys(
                u
                for u in urls
                if article_url(u)
                and (
                    self.publisher(u)
                    or "en.wikipedia.org/wiki/" in u
                    or u == topic.source_url
                    or u in self.index_records
                )
            )
        )

    async def targeted(self, topic):
        """Free documented index, open-access peer-reviewed full text only."""
        urls = []
        queries = [
            topic.research_query or (topic.primary_subject + " " + topic.narrative_angle),
            topic.primary_subject,
        ]
        for query in list(dict.fromkeys(queries))[: self.settings.index_requests]:
            endpoint = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
            try:
                response = await self.client.get(
                    endpoint,
                    params={
                        "query": "(" + query[:180] + ") AND OPEN_ACCESS:Y AND SRC:MED",
                        "format": "json",
                        "resultType": "core",
                        "pageSize": 5,
                    },
                    timeout=25,
                )
                response.raise_for_status()
                for record in response.json().get("resultList", {}).get("result", []):
                    types = " ".join(record.get("pubTypeList", {}).get("pubType", [])).lower()
                    if (
                        not record.get("pmcid")
                        or record.get("isOpenAccess") != "Y"
                        or any(word in types for word in ["preprint", "retracted", "retraction"])
                    ):
                        continue
                    title = record.get("title", "")
                    if relevance(topic, title, record.get("abstractText", "")) < 0.55:
                        continue
                    url = (
                        "https://www.ebi.ac.uk/europepmc/webservices/rest/"
                        + record["pmcid"]
                        + "/fullTextXML"
                    )
                    self.index_records[url] = record
                    urls.append(url)
                self.events.append(
                    dict(endpoint=str(response.url), status=200, kind="index", results=len(urls))
                )
            except Exception as exc:
                self.events.append(failure(exc, endpoint))
            if len(urls) >= self.settings.source_limit:
                break
        return list(dict.fromkeys(urls))

    async def retrieve_paper(self, url):
        # This endpoint explicitly serves open-access XML; no paywall/proxy fallback.
        record = self.index_records[url]
        code, _, xml = await self.bounded_get(url)
        if code != 200:
            raise Deferred(f"open-access full text HTTP {code}: {url}")
        soup = BeautifulSoup(xml, "xml")
        root = soup.find("article")
        if root is None or root.get("article-type") in {"retraction", "correction"}:
            raise Deferred("not a research article")
        text = "\n".join(
            p.get_text(" ", strip=True)
            for area in soup.select("abstract, body")
            for p in area.select("p")
        )
        if len(text) < 160:
            raise Deferred("insufficient research article text")
        publisher = soup.find("publisher-name")
        journal = record.get("journalInfo", {}).get("journal", {}).get("title", "")
        publisher = publisher.get_text(" ", strip=True) if publisher else journal
        if not publisher:
            raise Deferred("research publisher identity unavailable")
        self.journal_publishers[journal] = publisher
        doi = record.get("doi")
        origin = "https://doi.org/" + doi.lower() if doi else url
        return Source(
            url=url,
            canonical_url=origin,
            origin_id=origin,
            title=record.get("title", ""),
            text=excerpt_window(text, self.current_topic, limit=16000),
            publisher=publisher,
            credible=True,
            reliability_tier=1,
            primary_document=True,
            source_kind="peer_reviewed_open_access",
            publication_date=record.get("firstPublicationDate"),
            author=record.get("authorString"),
            links=[origin],
        )


def copied(a, b):
    if (
        (a.origin_id and a.origin_id == b.origin_id)
        or a.publisher == b.publisher
        or a.canonical_url == b.canonical_url
    ):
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


def verify(draft, sources, review, mode="strict"):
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
                if doc is None or evidence_text(citation.excerpt) not in evidence_text(
                    article_body(doc.text)
                ):
                    raise Deferred("invalid citation URL or excerpt")
                if f"{index}:{kind}:{j}" in allowed:
                    output.append(citation)
        credible = list(
            {c.url: documents[c.url] for c in support if documents[c.url].credible}.values()
        )
        count = independent_count(credible)
        risk, accepted, explanation = decide(item.text, item.risk, credible, count, mode)
        if accepted and not explicit_population(item.text, support):
            accepted = False
            explanation = "Population absent from cited evidence"
        if accepted and not explicit_causal_support(
            item.model_copy(update={"supporting": support})
        ):
            accepted = False
            explanation = "Causal explanation absent from cited evidence"
        if missing_evidence(item.text):
            accepted = False
            explanation = "No factual evidence in extraction"
        status = (
            "Disputed"
            if contrary
            else "Supported"
            if accepted
            else "Partially supported"
            if support
            else "Unverified"
        )
        claims.append(
            Claim(
                **item.model_dump(exclude={"supporting", "contradictory", "risk"}),
                supporting=support,
                contradictory=contrary,
                risk=risk,
                policy_explanation=explanation,
                source_tiers={s.url: s.reliability_tier for s in credible},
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
        self.partial = None
        try:
            async with asyncio.timeout(self.settings.research_timeout_s):
                return await self._run(topic)
        except (Deferred, TimeoutError) as exc:
            if self.partial is None:
                raise
            self.partial.failure_reason = str(exc) or "research deadline exceeded"
            self.partial.errors.append(self.partial.failure_reason)
            self.store.research(self.partial)
            return self.partial

    async def _run(self, topic):
        sources, errors, attempts = [], [], []
        self.retriever.events = []
        self.retriever.current_topic = topic
        self.partial = Research(topic_id=topic.topic_id, sources=[], claims=[], accepted=False)
        pending = await self.retriever.links(topic)
        visited = set()
        while pending and len(visited) < self.settings.source_limit * 3:
            publishers = {s.publisher for s in sources}
            pending = list(dict.fromkeys(pending))
            pending.sort(
                key=lambda u: (
                    u != topic.source_url,
                    self.retriever.publisher(u) in publishers,
                    u not in self.retriever.index_records,
                    -relevance(topic, u),
                )
            )
            url = pending.pop(0)
            if url in visited:
                continue
            visited.add(url)
            try:
                source = await self.retriever.retrieve(url)
                source.relevance = relevance(topic, source.title, source.text)
                accepted = source.relevance >= 0.55
                attempts.append(
                    dict(
                        url=url,
                        title=source.title,
                        publisher=source.publisher,
                        relevance=source.relevance,
                        accepted=accepted,
                        reason="relevant evidence" if accepted else "off-topic source",
                    )
                )
                # Follow only body references, before deciding whether to spend an evidence slot.
                pending.extend(
                    u
                    for u in source.links
                    if self.retriever.publisher(u) and article_url(u) and u not in visited
                )
                if accepted and source.url not in {s.url for s in sources}:
                    sources.append(source)
            except Exception as exc:
                errors.append(f"{url}: {exc}")
                attempts.append(dict(failure(exc, url), url=url, accepted=False, reason=str(exc)))
            self.partial.sources = list(sources)
            self.partial.errors = list(errors)
            self.partial.retrieval_log = list(attempts) + self.retriever.events
            if any(s.credible for s in sources) or len(sources) >= self.settings.source_limit:
                break
        result = Research(
            topic_id=topic.topic_id,
            sources=sources,
            claims=[],
            accepted=False,
            errors=errors,
            retrieval_log=attempts + self.retriever.events,
        )
        self.partial = result
        self.store.research(result)  # Evidence survives quota exhaustion.
        if not any(s.credible for s in sources):
            result.failure_reason = "no relevant reliable retrieved evidence"
            return result
        documents = [
            dict(
                url=s.url,
                title=s.title,
                text=excerpt_window(s.text, topic, limit=1500),
                publication_date=s.publication_date,
                publisher=s.publisher,
            )
            for s in sorted(sources, key=lambda s: (not s.credible, -s.relevance))[:4]
        ]
        blocks = evidence_blocks(documents)
        extracted = await self.llm.ask(
            "Find a specific question behind the proposed angle. Extract three to five connected facts where supported, each independently established by its evidence excerpt, answering what happens, how or why, and what changes as a result. Preserve the exact population named in each excerpt. Never infer species from a general mechanism. The initial angle is only a proposal: revise it to a specific, visually clear narrative supported by available facts. Return narrative_angle and final_title. Prefer ordinary established facts. Classify risk honestly; quantitative, extraordinary, disputed and high-risk claims require stronger evidence. Mark essential claims central. For supporting and contradictory evidence return only the provided E-number IDs. Never invent evidence IDs or use unsupported prior knowledge.",
            {
                "topic": dict(
                    subject=topic.primary_subject,
                    question=topic.narrative_angle,
                    query=topic.research_query,
                ),
                "evidence": {key: value.excerpt for key, value in blocks.items()},
            },
            EvidenceDraft,
        )
        draft = materialize(extracted, blocks)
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
            {"pairs": pairs, "subject": topic.primary_subject},
            EvidenceReview,
        )
        result.claims = verify(draft, sources, review, self.settings.acceptance_policy)
        central = [c for c in result.claims if c.central]
        result.accepted = bool(central) and all(
            c.verification_status == "Supported" for c in central
        )
        if not result.accepted:
            supported = [c for c in result.claims if c.verification_status == "Supported"]
            if supported:
                angle = await self.llm.ask(
                    "Construct one specific curiosity-driven title and narrative angle under 60 seconds using ONLY these verified claims. Return their claim_ids. Do not introduce any new factual premise; prefer a question about the supported mechanism.",
                    {
                        "subject": topic.primary_subject,
                        "claims": [dict(claim_id=c.claim_id, text=c.text) for c in supported],
                    },
                    SupportedAngle,
                )
                allowed = {c.claim_id for c in supported}
                if set(angle.claim_ids) <= allowed:
                    for claim in result.claims:
                        claim.central = claim.claim_id in angle.claim_ids
                    draft.narrative_angle, draft.final_title = angle.angle, angle.title
                    result.accepted = True
        if result.accepted:
            topic.narrative_angle = draft.narrative_angle or topic.narrative_angle
            topic.title = draft.final_title or topic.title
        else:
            result.failure_reason = "central claims failed risk/evidence verification"
        self.store.research(result)
        return result
