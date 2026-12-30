"""Article-only references and deterministic topical ranking."""

import re
from urllib.parse import unquote, urljoin, urlsplit

from bs4 import BeautifulSoup

from topics.models import normalize

STOP = set(
    [
        "a",
        "an",
        "the",
        "of",
        "for",
        "in",
        "on",
        "at",
        "to",
        "and",
        "or",
        "how",
        "why",
        "what",
        "does",
        "do",
        "is",
        "are",
        "with",
        "from",
        "this",
        "that",
        "its",
        "their",
        "new",
        "study",
        "reveals",
        "discovery",
        "about",
        "can",
    ]
)
BAD_SEGMENTS = {
    "email",
    "newsletters",
    "category",
    "categories",
    "tag",
    "tags",
    "topic",
    "topics",
    "search",
    "subscribe",
    "subscription",
    "subscriptions",
    "membership",
    "donate",
    "login",
    "signin",
    "signup",
    "register",
    "privacy",
    "terms",
    "contact",
    "about",
    "newsfeeds.htm",
    "feed",
    "rss",
    "science-explorer",
}
SOCIAL = {
    "facebook.com",
    "twitter.com",
    "x.com",
    "instagram.com",
    "linkedin.com",
    "youtube.com",
    "tiktok.com",
    "pinterest.com",
}


def article_url(url):
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    segments = set(parts.path.lower().strip("/").split("/"))
    return (
        parts.scheme in {"http", "https"}
        and bool(host)
        and not any(host == h or host.endswith("." + h) for h in SOCIAL)
        and bool(parts.path.strip("/"))
        and not segments & BAD_SEGMENTS
        and not host.startswith(("subscribe.", "shop."))
        and not (host.endswith("sciencedaily.com") and parts.path.startswith("/news/"))
    )


def body_links(html, url):
    soup = BeautifulSoup(html, "html.parser")
    for node in soup.select(
        'nav, header, footer, aside, form, script, style, [role="navigation"], [class*="related"], [class*="share"], [class*="subscribe"], [class*="menu"]'
    ):
        node.decompose()
    body = soup.select_one('article, [itemprop="articleBody"], .mw-parser-output, #story, main')
    if body is None:
        # Only prose links; never walk every anchor in an unknown page layout.
        anchors = soup.select('p a[href], li[id^="cite_note"] a[href]')
    else:
        anchors = body.select(
            'p a[href], li[id^="cite_note"] a[href], .references a[href], [class*="reference"] a[href], [id*="reference"] a[href], .journal a[href], #journal_references a[href]'
        )
    return list(
        dict.fromkeys(
            urljoin(url, a["href"]).split("#")[0]
            for a in anchors
            if article_url(urljoin(url, a["href"]))
        )
    )


def terms(text):
    return {w for w in normalize(text).split() if len(w) > 2 and w not in STOP}


def relevance(topic, title, text=""):
    subject = terms(topic.primary_subject)
    query = terms(topic.research_query or topic.narrative_angle or topic.title)
    heading = terms(unquote(title))
    body = terms(text[:14000])
    # Subject presence is mandatory; a generic shared word cannot qualify a page.
    subject_match = len(subject & (heading | body)) / max(1, len(subject))
    query_match = len(query & (heading | body)) / max(1, len(query))
    return round(0.7 * subject_match + 0.3 * query_match, 4)


def article_body(text):
    """Keep verbatim article prose. Reference links remain available for retrieval."""
    lines = []
    for line in text.splitlines(keepends=True):
        raw = line.strip().strip("#").strip()
        if re.fullmatch(
            r"(?:[-*]\s*)?(?:(?:journal|selected)\s+)?(?:references?|bibliography|"
            r"literature cited|works cited|further reading|references and notes)"
            r"(?:\s*\[edit\])?:?",
            raw,
            re.I,
        ):
            break
        if (
            re.match(r"(?:[-*]\s*)?[↑^]", raw)
            or re.match(r"""[-*]\s+(?:\d{1,3}\s+){2,}(?=["“A-Z])""", raw)
            or (
                re.match(r"(?:[-*]\s*)?(?:\[\d+\]|\d+[.)])\s+", raw)
                and re.search(r"\b(?:doi:|pmid|isbn)|\((?:19|20)\d\d", raw, re.I)
            )
        ):
            continue
        lines.append(line)
    return "".join(lines)


def excerpt_window(text, topic, limit=6500):
    text = article_body(text)
    if len(text) <= limit:
        return text
    # Preserve contiguous verbatim paragraphs; select the relevant part, not just the introduction.
    paragraphs = re.split(r"\n+", text)
    ranked = sorted(
        range(len(paragraphs)), key=lambda i: relevance(topic, "", paragraphs[i]), reverse=True
    )
    chosen, size = set(), 0
    for index in ranked:
        if size + len(paragraphs[index]) <= limit:
            chosen.add(index)
            size += len(paragraphs[index]) + 1
    return "\n".join(paragraphs[i] for i in sorted(chosen)) or text[:limit]
