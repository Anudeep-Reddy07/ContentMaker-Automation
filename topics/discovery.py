"""Keyless, bounded Wikipedia, pageview and RSS discovery."""

import asyncio
from datetime import UTC, datetime, timedelta
from urllib.parse import quote

import feedparser

from topics.models import Topic, identity

WIKI = "https://en.wikipedia.org/w/api.php"


class Discovery:
    def __init__(self, client, settings):
        self.client, self.settings = client, settings
        self.errors = []

    async def wiki(self, **params):
        response = await self.client.get(
            WIKI, params={"format": "json", "formatversion": 2, **params}, timeout=25
        )
        response.raise_for_status()
        return response.json()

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
                self.errors.append(f"{name} RSS: {type(exc).__name__}")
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
                self.errors.append(f"{name} Wikipedia: {type(exc).__name__}")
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
            self.errors.append(f"Pageviews: {type(exc).__name__}")
        return list({t.topic_id: t for t in topics}.values())[:count]
