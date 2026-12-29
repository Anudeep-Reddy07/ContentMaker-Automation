"""Keyless, bounded Wikipedia, pageview and RSS discovery."""

import asyncio
import re
from datetime import UTC, datetime, timedelta
from urllib.parse import quote

import feedparser

from topics.http import Wikipedia, failure
from topics.models import Topic, identity

WIKI = "https://en.wikipedia.org/w/api.php"


class Discovery:
    def __init__(self, client, settings):
        self.client, self.settings = client, settings
        self.errors = []
        self.wikipedia = Wikipedia(client)

    async def wiki(self, **params):
        return await self.wikipedia.query(**params)

    async def article(self, title, category, source="wikipedia", popularity=0):
        data = await self.wiki(
            action="query",
            titles=title,
            prop="extracts|info",
            exintro=1,
            explaintext=1,
            inprop="url",
            redirects=1,
        )
        page = data["query"]["pages"][0]
        title = page["title"]
        if page.get("missing") or title.startswith(("List of", "Category:", "Portal:")):
            return None
        return Topic(
            topic_id=identity(title),
            title=title,
            category=category,
            description=page.get("extract", "")[:1800],
            primary_subject=title,
            discovery_source=source,
            source_url=page.get(
                "fullurl", "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))
            ),
            classification="trending" if popularity else "evergreen",
            popularity=popularity,
        )

    async def leads(self, name, searches, limit):
        """Sample several event/action searches instead of the first alphabetical articles."""
        items = []
        for query in searches[: max(1, (limit + 2) // 3)]:
            try:
                data = await self.wiki(
                    action="query",
                    generator="search",
                    gsrsearch=query,
                    gsrlimit=6,
                    prop="extracts|info",
                    exintro=1,
                    explaintext=1,
                    exlimit="max",
                    inprop="url",
                )
                articles = sorted(
                    data.get("query", {}).get("pages", []), key=lambda p: p.get("index", 99)
                )
                for rank, page in enumerate(articles):
                    title = page["title"]
                    if (
                        title.startswith(("List of", "Timeline of", "Category:"))
                        or re.search(r"\((film|TV series|novel|disambiguation)\)", title)
                        or len(page.get("extract", "")) < 150
                        or not page.get("fullurl")
                    ):
                        continue
                    items.append(
                        (
                            rank,
                            Topic(
                                topic_id=identity(title),
                                title=title,
                                category=name,
                                description=page["extract"][:1800],
                                primary_subject=title,
                                discovery_source="wikipedia",
                                source_url=page["fullurl"],
                            ),
                        )
                    )
            except Exception as exc:
                self.errors.append(f"{name} action search: {failure(exc, WIKI)}")
        # Surface the first result for each story angle before deepening
        # any one query. Preserve provider order for equally ranked leads.
        return [t for _, t in sorted(items, key=lambda pair: pair[0])]

    async def category(self, name, cfg, limit):
        topics = []
        feed_topics = []
        for feed in cfg.feeds[:2]:
            try:
                response = await self.client.get(feed, timeout=25, follow_redirects=True)
                response.raise_for_status()
                for entry in feedparser.parse(response.content).entries[: limit * 2]:
                    title = entry.get("title", "").strip()
                    if len(title) >= 3 and entry.get("link"):
                        feed_topics.append(
                            Topic(
                                topic_id=identity(title),
                                title=title,
                                category=name,
                                description=entry.get("summary", "")[:1800],
                                primary_subject=title,
                                discovery_source="rss",
                                source_url=entry.link,
                            )
                        )
            except Exception as exc:
                self.errors.append(f"{name} RSS: {failure(exc, feed)}")
        if self.settings.story_mode:
            actions = await self.leads(name, cfg.searches, limit)
            # Interleave sources before truncation and remove previously covered stories.
            from itertools import zip_longest

            pool = [t for pair in zip_longest(feed_topics, actions) for t in pair if t]
            topics = [
                t
                for t in {t.topic_id: t for t in pool}.values()
                if not getattr(self, "covered", None) or not self.covered(t)
            ]
            feed_topics = []
        for title in cfg.evergreen[: max(1, limit // 2)]:
            if len(topics) >= limit:
                break
            try:
                item = await self.article(title, name)
                if item:
                    topics.append(item)
            except Exception as exc:
                self.errors.append(f"{name} evergreen: {failure(exc)}")
        topics.extend(feed_topics[: max(1, limit // 2)])
        for seed in cfg.wikipedia:
            if len(topics) >= limit:
                break
            try:
                data = await self.wiki(
                    action="query",
                    list="categorymembers",
                    cmtitle="Category:" + seed,
                    cmnamespace=0,
                    cmlimit=min(limit, 30),
                )
                titles = [p["title"] for p in data["query"]["categorymembers"]]
                if not titles:
                    data = await self.wiki(
                        action="query", list="search", srsearch=seed, srlimit=min(limit, 20)
                    )
                    titles = [p["title"] for p in data["query"]["search"]]
                for title in titles[: limit - len(topics)]:
                    topic = await self.article(title, name)
                    if topic:
                        topics.append(topic)
            except Exception as exc:
                self.errors.append(f"{name} Wikipedia: {failure(exc, WIKI)}")
        known = {t.topic_id for t in topics}
        topics.extend(t for t in feed_topics if t.topic_id not in known)
        return list({t.topic_id: t for t in topics}.values())[:limit]

    async def run(self, categories, count):
        per_category = max(3, (count + len(categories) - 1) // len(categories))
        groups = await asyncio.gather(
            *(
                self.category(name, self.settings.categories[name], per_category)
                for name in categories
            )
        )
        # Round-robin avoids letting the first category consume the entire run.
        topics = [group[i] for i in range(per_category) for group in groups if i < len(group)]
        yesterday = datetime.now(UTC) - timedelta(days=2)
        try:
            url = (
                "https://wikimedia.org/api/rest_v1/metrics/pageviews/top/en.wikipedia/all-access/"
                + yesterday.strftime("%Y/%m/%d")
            )
            response = await self.client.get(url, timeout=25)
            response.raise_for_status()
            popular = {
                p["article"].replace("_", " "): p["views"]
                for p in response.json()["items"][0]["articles"]
            }
            # Popularity annotates category-relevant candidates; it never overrides relevance.
            for topic in topics:
                if topic.title in popular:
                    topic.classification, topic.popularity = "trending", popular[topic.title]
        except Exception as exc:
            self.errors.append(f"Pageviews: {failure(exc, url)}")
        pool = list({t.topic_id: t for t in topics}.values())
        # Filter the bounded round-robin pool before truncation. The store still
        # checks aliases and same-run duplicates on admission.
        if getattr(self, "covered", None):
            pool = [t for t in pool if not self.covered(t)]
        return pool[:count]
