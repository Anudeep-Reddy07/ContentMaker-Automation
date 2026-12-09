"""General web media extraction with Scrapy, plus approved-site discovery.

Two responsibilities live here:

1. :func:`extract_media_refs` -- a single, tested HTML extractor covering normal
   images, ``srcset``/lazy attributes, ``<video>``/``<source>``, Open Graph,
   JSON-LD and explicit download links.
2. :class:`SiteDiscoveryProvider` -- one provider per approved site in
   ``providers.yaml``. Search either goes through a documented JSON search API
   (``internet_archive``) or through a configured HTML search page which is
   fetched with Scrapy (robots.txt always obeyed).

Deliberate limitation: unrestricted general-web search (Google/Bing/DuckDuckGo
scraping) is **not** implemented. Those interfaces require paid keys or
prohibit automated access, so this module only queries explicitly approved
sites and documented public APIs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup

from core.config import Settings, SiteConfig, WebRegistry
from core.exceptions import ProviderError
from core.logging import get_logger
from core.schemas import (
    DiscoveryMethod,
    LicenseInfo,
    LicenseStatus,
    MediaCandidate,
    MediaType,
)
from media.licensing import build_attribution, classify_license
from scrapers.base import BaseProvider
from scrapers.browser import render_page

logger = get_logger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".m4v"}

LAZY_ATTRS = (
    "data-src",
    "data-lazy-src",
    "data-original",
    "data-lazy",
    "data-url",
    "data-image",
    "data-thumb",
    "data-full-src",
)
LAZY_SRCSET_ATTRS = ("data-srcset", "data-lazy-srcset")

_TRACKING_PIXEL_MAX = 3


@dataclass
class MediaRef:
    url: str
    kind: MediaType
    source: str
    alt: str | None = None
    width: int | None = None
    height: int | None = None


@dataclass
class PageMedia:
    source_page_url: str
    title: str | None = None
    refs: list[MediaRef] = field(default_factory=list)
    license_name: str | None = None
    license_url: str | None = None


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------
def _clean_url(raw: str | None) -> str | None:
    if not raw:
        return None
    value = raw.strip()
    if not value or value.startswith(("data:", "javascript:", "#")):
        return None
    return value


def _best_from_srcset(srcset: str | None) -> str | None:
    """Pick the highest-resolution candidate from a ``srcset`` attribute."""
    if not srcset:
        return None
    best: tuple[float, str] | None = None
    for part in srcset.split(","):
        bits = part.strip().split()
        if not bits:
            continue
        url = bits[0]
        score = 1.0
        if len(bits) > 1:
            descriptor = bits[1].lower()
            try:
                if descriptor.endswith("w"):
                    score = float(descriptor[:-1])
                elif descriptor.endswith("x"):
                    score = float(descriptor[:-1]) * 1000
            except ValueError:
                score = 1.0
        if best is None or score > best[0]:
            best = (score, url)
    return best[1] if best else None


def _domain_allowed(url: str, allowed_domains: list[str] | None) -> bool:
    if not allowed_domains:
        return True
    host = (urlsplit(url).hostname or "").lower()
    return any(host == d.lower() or host.endswith("." + d.lower()) for d in allowed_domains)


def _kind_from_url(url: str) -> MediaType | None:
    path = urlsplit(url).path.lower()
    suffix = Path(path).suffix
    if suffix in IMAGE_EXTENSIONS:
        return MediaType.IMAGE
    if suffix in VIDEO_EXTENSIONS:
        return MediaType.VIDEO
    return None


def extract_media_refs(
    html: str,
    base_url: str,
    *,
    allowed_domains: list[str] | None = None,
    allow_video: bool = True,
) -> list[MediaRef]:
    """Extract every plausible media reference from an HTML document."""
    soup = BeautifulSoup(html, "lxml")
    refs: dict[str, MediaRef] = {}

    def add(
        raw: str | None,
        kind: MediaType,
        source: str,
        alt: str | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        cleaned = _clean_url(raw)
        if not cleaned:
            return
        absolute = urljoin(base_url, cleaned)
        if not absolute.startswith(("http://", "https://")):
            return
        if not _domain_allowed(absolute, allowed_domains):
            return
        if kind == MediaType.VIDEO and not allow_video:
            return
        if (
            width is not None
            and height is not None
            and width <= _TRACKING_PIXEL_MAX
            and height <= _TRACKING_PIXEL_MAX
        ):
            return
        existing = refs.get(absolute)
        if existing is not None:
            return
        refs[absolute] = MediaRef(
            url=absolute, kind=kind, source=source, alt=alt, width=width, height=height
        )

    # <img> with normal, lazy and responsive sources
    for img in soup.find_all("img"):
        alt = img.get("alt")
        width = _int(img.get("width"))
        height = _int(img.get("height"))
        primary = _clean_url(img.get("src"))
        if primary is None:
            for attr in LAZY_ATTRS:
                primary = _clean_url(img.get(attr))
                if primary:
                    break
        add(primary, MediaType.IMAGE, "img", alt, width, height)
        srcset = img.get("srcset")
        for attr in LAZY_SRCSET_ATTRS:
            srcset = srcset or img.get(attr)
        add(_best_from_srcset(srcset), MediaType.IMAGE, "img_srcset", alt, width, height)
        for attr in LAZY_ATTRS:
            add(img.get(attr), MediaType.IMAGE, "img_lazy", alt, width, height)

    # <picture><source srcset>
    for source_tag in soup.find_all("source"):
        srcset = source_tag.get("srcset")
        kind = (
            MediaType.VIDEO
            if (source_tag.get("type") or "").startswith("video/")
            else MediaType.IMAGE
        )
        add(_best_from_srcset(srcset), kind, "source_srcset")
        add(source_tag.get("src"), kind, "source_src")

    # <video> and its sources
    for video in soup.find_all("video"):
        add(video.get("src"), MediaType.VIDEO, "video")
        add(video.get("poster"), MediaType.IMAGE, "video_poster")
    for source_tag in soup.find_all("source"):
        if (source_tag.get("type") or "").startswith("video/"):
            add(source_tag.get("src"), MediaType.VIDEO, "video_source")

    # Open Graph / Twitter cards / link rel=image_src
    for meta in soup.find_all("meta"):
        prop = (meta.get("property") or meta.get("name") or "").lower()
        content = meta.get("content")
        if prop in {"og:image", "og:image:url", "og:image:secure_url", "twitter:image"}:
            add(content, MediaType.IMAGE, "og_image")
        elif prop in {"og:video", "og:video:url", "og:video:secure_url"}:
            add(content, MediaType.VIDEO, "og_video")
    for link in soup.find_all("link"):
        if (link.get("rel") or []) and "image_src" in [str(r).lower() for r in link.get("rel")]:
            add(link.get("href"), MediaType.IMAGE, "link_image_src")

    # Explicit downloadable media links
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"]
        kind = _kind_from_url(urljoin(base_url, href))
        if kind is not None:
            add(href, kind, "anchor", anchor.get_text(strip=True)[:200] or None)

    # JSON-LD structured data
    for script in soup.find_all("script", type=lambda v: v and "ld+json" in v.lower()):
        payload = script.string or script.get_text()
        for url, kind in _walk_jsonld(payload):
            add(url, kind, "jsonld")

    return list(refs.values())


def _walk_jsonld(payload: str | None) -> list[tuple[str, MediaType]]:
    if not payload:
        return []
    try:
        data = json.loads(payload)
    except (ValueError, TypeError):
        return []
    found: list[tuple[str, MediaType]] = []

    def walk(node: Any, context: str = "") -> None:
        if isinstance(node, dict):
            node_type = str(node.get("@type") or context).lower()
            for key, value in node.items():
                if isinstance(value, str):
                    key_lower = key.lower()
                    if key_lower in {"contenturl", "embedurl", "url", "thumbnailurl"}:
                        kind = (
                            MediaType.VIDEO
                            if node_type in {"videoobject", "video"}
                            else MediaType.IMAGE
                            if node_type in {"imageobject", "image"}
                            else _kind_from_url(value) or MediaType.IMAGE
                        )
                        found.append((value, kind))
                elif isinstance(value, (list, dict)):
                    walk(value, node_type)
        elif isinstance(node, list):
            for entry in node:
                walk(entry, context)

    walk(data)
    return found


def detect_page_license(html: str) -> tuple[str | None, str | None]:
    """Return (license_name, license_url) only from explicit license markup."""
    soup = BeautifulSoup(html, "lxml")
    # schema.org microdata, used by image sites that declare a per-item
    # ``license`` property (e.g. <meta itemprop="license" content="...">).
    for tag in soup.find_all(attrs={"itemprop": "license"}):
        value = tag.get("content") or tag.get("href") or tag.get_text(" ", strip=True)
        if value:
            return None, value
    for anchor in soup.find_all("a", href=True):
        rel = [str(r).lower() for r in (anchor.get("rel") or [])]
        if "license" in rel:
            return anchor.get_text(" ", strip=True) or None, anchor["href"]
    for link in soup.find_all("link", href=True):
        rel = [str(r).lower() for r in (link.get("rel") or [])]
        if "license" in rel:
            return None, link["href"]
    for meta in soup.find_all("meta"):
        key = (meta.get("name") or meta.get("property") or "").lower()
        if key in {"license", "dc.rights", "rights"}:
            content = meta.get("content")
            if content and content.startswith("http"):
                return None, content
            if content:
                return content, None
    return None, None


def _float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> int | None:
    try:
        return int(float(value)) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Scrapy page fetching
# ---------------------------------------------------------------------------
def _spider_module():
    """Import Scrapy lazily so importing this module stays cheap."""
    import scrapy

    class ApprovedPageSpider(scrapy.Spider):  # type: ignore[misc]
        name = "approved_page"

        def __init__(self, start_urls: list[str], allowed_domains: list[str], **kwargs: Any):
            super().__init__(**kwargs)
            self.start_urls = start_urls
            self.allowed_domains = allowed_domains

        def parse(self, response):  # type: ignore[no-untyped-def]
            html = response.text
            refs = extract_media_refs(
                html,
                response.url,
                allowed_domains=self.allowed_domains or None,
                allow_video=True,
            )
            license_name, license_url = detect_page_license(html)
            title = None
            if response.css("title::text"):
                title = response.css("title::text").get()
            yield {
                "source_page_url": response.url,
                "title": title,
                "license_name": license_name,
                "license_url": license_url,
                "refs": [
                    {
                        "url": r.url,
                        "kind": r.kind.value,
                        "source": r.source,
                        "alt": r.alt,
                        "width": r.width,
                        "height": r.height,
                    }
                    for r in refs
                ],
                "status": response.status,
            }

    return ApprovedPageSpider


def scrape_pages(
    urls: list[str],
    *,
    user_agent: str,
    respect_robots: bool = True,
    timeout_s: float = 30.0,
    download_delay_s: float = 1.0,
    allowed_domains: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch pages in a subprocess through Scrapy and return extraction results."""
    if not urls:
        return []
    import scrapy
    from scrapy.crawler import CrawlerProcess

    ApprovedPageSpider = _spider_module()
    results: list[dict[str, Any]] = []

    def collect(item: dict[str, Any]) -> None:
        results.append(item)

    settings = {
        "ROBOTSTXT_OBEY": respect_robots,
        "USER_AGENT": user_agent,
        "DOWNLOAD_TIMEOUT": timeout_s,
        "LOG_LEVEL": "ERROR",
        "COOKIES_ENABLED": False,
        "TELNETCONSOLE_ENABLED": False,
        "CONCURRENT_REQUESTS": 2,
        "DOWNLOAD_DELAY": download_delay_s,
        "AUTOTHROTTLE_ENABLED": True,
        "AUTOTHROTTLE_START_DELAY": download_delay_s,
        "REDIRECT_ENABLED": True,
        "HTTPERROR_ALLOW_ALL": True,
        "ITEM_PIPELINES": {},
        "REQUEST_FINGERPRINTER_IMPLEMENTATION": "2.7",
        "TWISTED_REACTOR": "twisted.internet.asyncioreactor.AsyncioSelectorReactor",
    }
    process = CrawlerProcess(settings=settings)
    crawler = process.create_crawler(ApprovedPageSpider)
    crawler.signals.connect(collect, signal=scrapy.signals.item_scraped)
    process.crawl(crawler, start_urls=urls, allowed_domains=allowed_domains or [])
    process.start()  # blocks until finished
    return results


_RUNNER_SENTINEL = "--manifest"


def _run_in_subprocess(
    urls: list[str],
    *,
    user_agent: str,
    respect_robots: bool,
    timeout_s: float,
    download_delay_s: float,
    allowed_domains: list[str] | None,
) -> list[dict[str, Any]]:
    import subprocess

    with tempfile.TemporaryDirectory(prefix="scrape-") as tmp:
        manifest = Path(tmp) / "manifest.json"
        out = Path(tmp) / "out.jsonl"
        manifest.write_text(
            json.dumps(
                {
                    "urls": urls,
                    "user_agent": user_agent,
                    "respect_robots": respect_robots,
                    "timeout_s": timeout_s,
                    "download_delay_s": download_delay_s,
                    "allowed_domains": allowed_domains or [],
                    "out": str(out),
                }
            ),
            encoding="utf-8",
        )
        project_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, "-m", "scrapers.web_scraper", _RUNNER_SENTINEL, str(manifest)],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=max(60.0, timeout_s * len(urls) + 20.0),
            check=False,
        )
        if proc.returncode != 0:
            logger.warning("scrapy subprocess failed: %s", (proc.stderr or "")[-800:])
        if not out.exists():
            return []
        results = []
        for line in out.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    results.append(json.loads(line))
                except ValueError:
                    continue
        return results


# ---------------------------------------------------------------------------
# Discovery provider (one instance per approved site)
# ---------------------------------------------------------------------------
class SiteDiscoveryProvider(BaseProvider):
    """Provider backed by one approved site in the web registry."""

    supported_media_types = (MediaType.IMAGE, MediaType.VIDEO)

    def __init__(
        self,
        cfg,  # type: ignore[no-untyped-def]
        settings: Settings,
        client: httpx.AsyncClient,
        *,
        site: SiteConfig,
        registry: WebRegistry,
    ) -> None:
        super().__init__(cfg, settings, client)
        self.site = site
        self.registry = registry
        self.name = f"web:{site.name}"

    @property
    def max_queries(self) -> int | None:
        if self.site.max_queries is not None:
            return self.site.max_queries
        return self.cfg.max_queries

    async def search(
        self, query: str, *, limit: int, media_type: MediaType | None = None
    ) -> list[MediaCandidate]:
        if self.site.adapter == "internet_archive":
            return await self._search_internet_archive(query, limit, media_type)
        if self.site.adapter == "html_search_page":
            return await self._search_html_page(query, limit, media_type)
        raise ProviderError(f"{self.name}: unknown adapter {self.site.adapter!r}")

    # -- Internet Archive (documented JSON API, keyless) -----------------
    async def _search_internet_archive(
        self, query: str, limit: int, media_type: MediaType | None
    ) -> list[MediaCandidate]:
        base = (self.site.search_base or "https://archive.org").rstrip("/")
        if media_type == MediaType.VIDEO:
            media_clause = "mediatype:movies"
        elif media_type == MediaType.IMAGE:
            media_clause = "mediatype:image"
        else:
            media_clause = "mediatype:(image OR movies)"
        params: list[tuple[str, str]] = [
            ("q", f"({query}) AND {media_clause}"),
            ("rows", str(min(max(limit, 1), 20))),
            ("page", "1"),
            ("output", "json"),
            ("fl[]", "identifier"),
            ("fl[]", "title"),
            ("fl[]", "creator"),
            ("fl[]", "licenseurl"),
            ("fl[]", "mediatype"),
        ]
        payload = await self._get_json(f"{base}/advancedsearch.php", params)
        docs = payload.get("response", {}).get("docs", []) or []

        candidates: list[MediaCandidate] = []
        for doc in docs:
            decision = classify_license(None, doc.get("licenseurl"))
            if decision.status != LicenseStatus.VERIFIED:
                continue  # conservative: no verifiable license => skip entirely
            resolved = await self._resolve_archive_item(doc, base, media_type)
            if resolved is None:
                continue
            media_url, kind, size, mime, width, height, duration = resolved
            candidates.append(
                self.build_candidate(
                    media_url=media_url,
                    media_type=kind,
                    search_query=query,
                    license_name=decision.license_name,
                    license_url=doc.get("licenseurl"),
                    creator=doc.get("creator") if isinstance(doc.get("creator"), str) else None,
                    title=doc.get("title") if isinstance(doc.get("title"), str) else None,
                    preview_url=media_url if kind == MediaType.IMAGE else None,
                    source_page_url=f"{base}/details/{doc.get('identifier')}",
                    width=width,
                    height=height,
                    duration=duration,
                    file_size=size,
                    mime_type=mime,
                    id_hint=str(doc.get("identifier")),
                    discovery_method=DiscoveryMethod.SITE_API,
                )
            )
            if len(candidates) >= limit:
                break
        return candidates

    async def _resolve_archive_item(
        self, doc: dict[str, Any], base: str, media_type: MediaType | None
    ) -> tuple[str, MediaType, int | None, str | None, int | None, int | None, float | None] | None:
        identifier = doc.get("identifier")
        if not identifier:
            return None
        try:
            metadata = await self._get_json(f"{base}/metadata/{identifier}")
        except ProviderError as exc:
            logger.debug("%s: metadata failed for %s: %s", self.name, identifier, exc)
            return None
        files = metadata.get("files") or []
        want_video = media_type in (MediaType.VIDEO, None)
        want_image = media_type in (MediaType.IMAGE, None)

        def score(entry: dict[str, Any]) -> int:
            fmt = (entry.get("format") or "").lower()
            name = (entry.get("name") or "").lower()
            if "thumbnail" in fmt or name.endswith(("_thumb.jpg", ".gif")):
                return -1
            if name.endswith(".mp4"):
                return 100
            if name.endswith((".jpg", ".jpeg", ".png", ".webp")):
                return 50
            return -1

        allowed = [f for f in files if score(f) >= 0]
        if not allowed:
            return None

        videos = [f for f in allowed if (f.get("name") or "").lower().endswith(".mp4")]
        images = [
            f
            for f in allowed
            if (f.get("name") or "").lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]
        chosen: dict[str, Any] | None = None
        kind: MediaType | None = None
        if want_video and videos:
            limit_bytes = self.settings.limits.max_video_size_mb * 1024 * 1024
            sized = [
                v for v in videos if _int(v.get("size")) and _int(v.get("size")) <= limit_bytes
            ]
            chosen = max(sized or videos, key=lambda f: _int(f.get("size")) or 0)
            kind = MediaType.VIDEO
        elif want_image and images:
            chosen = max(images, key=lambda f: _int(f.get("size")) or 0)
            kind = MediaType.IMAGE
        if chosen is None or kind is None:
            return None

        name = chosen.get("name")
        if not name:
            return None
        url = f"{base}/download/{identifier}/{name}"
        mime = "video/mp4" if kind == MediaType.VIDEO else _mime_for(name)
        # Archive.org reports the runtime as ``length`` (seconds). Without it a
        # large movie cannot be reduced to a bounded segment and is lost to the
        # byte cap.
        duration = _float(chosen.get("length")) if kind == MediaType.VIDEO else None
        return url, kind, _int(chosen.get("size")), mime, None, None, duration

    # -- Configured HTML search page (Scrapy or Playwright) --------------
    async def _search_html_page(
        self, query: str, limit: int, media_type: MediaType | None
    ) -> list[MediaCandidate]:
        template = self.site.search_url_template
        if not template:
            raise ProviderError(f"{self.name}: search_url_template is required")
        if "{" not in template:
            raise ProviderError(f"{self.name}: search_url_template must contain {{query}}")
        from urllib.parse import quote_plus

        search_url = template.replace("{query}", quote_plus(query))
        allowed = self.site.allowed_domains or [urlsplit(search_url).hostname or ""]
        if self.site.render_js:
            if not self.registry.allow_js_rendering:
                raise ProviderError(
                    f"{self.name}: render_js is set but web_registry.allow_js_rendering is false"
                )
            pages = [await self._render_page(search_url, allowed)]
            method = DiscoveryMethod.PLAYWRIGHT
        else:
            pages = await asyncio.to_thread(
                _run_in_subprocess,
                [search_url],
                user_agent=self.settings.app.user_agent,
                respect_robots=self.registry.respect_robots_txt,
                timeout_s=self.timeout_s,
                download_delay_s=self.registry.request_delay_s,
                allowed_domains=allowed,
            )
            method = DiscoveryMethod.WEBPAGE_SCRAPE

        candidates: list[MediaCandidate] = []
        for page in pages:
            decision, license_override = self._page_license(page)
            if decision.status != LicenseStatus.VERIFIED:
                logger.debug(
                    "%s: skipping %s (unverified license)", self.name, page.get("source_page_url")
                )
                continue
            for ref in page.get("refs", []):
                kind = MediaType(ref.get("kind", "image"))
                if media_type is not None and kind != media_type:
                    continue
                if kind.value not in self.site.allowed_media_types:
                    continue
                candidates.append(
                    self.build_candidate(
                        media_url=ref["url"],
                        media_type=kind,
                        search_query=query,
                        license_name=decision.license_name,
                        license_url=decision.license_url,
                        title=page.get("title") or ref.get("alt"),
                        preview_url=ref["url"],
                        source_page_url=page.get("source_page_url"),
                        width=ref.get("width"),
                        height=ref.get("height"),
                        id_hint=ref["url"],
                        discovery_method=method,
                        license_override=license_override,
                    )
                )
                if len(candidates) >= limit:
                    return candidates
        return candidates

    def _page_license(self, page: dict[str, Any]):
        """Resolve the page licence, with an optional site-level policy fallback."""
        license_name = page.get("license_name")
        license_url = page.get("license_url")
        decision = classify_license(license_name, license_url)
        if decision.status != LicenseStatus.VERIFIED and self.site.license_rule == "site_policy":
            decision = classify_license(self.site.license_name, self.site.license_url)
        if decision.status != LicenseStatus.VERIFIED:
            return decision, None
        override = LicenseInfo(
            license_name=decision.license_name,
            license_url=decision.license_url,
            status=decision.status,
            requires_attribution=decision.requires_attribution,
            reason=decision.reason,
            evidence=(
                f"page metadata ({page.get('source_page_url')})"
                if page.get("license_url")
                else f"site policy for {self.site.name}"
            ),
            attribution_text=build_attribution(
                creator=None,
                license_name=decision.license_name,
                license_url=decision.license_url,
                source_page_url=page.get("source_page_url"),
                provider=self.name,
                title=page.get("title"),
            ),
        )
        return decision, override

    async def _render_page(self, search_url: str, allowed: list[str]) -> dict[str, Any]:
        html = await render_page(
            search_url,
            user_agent=self.settings.app.user_agent,
            allowed_domains=allowed,
            respect_robots=self.registry.respect_robots_txt,
        )
        soup = BeautifulSoup(html, "lxml")
        refs = extract_media_refs(
            html, search_url, allowed_domains=allowed or None, allow_video=True
        )
        license_name, license_url = detect_page_license(html)
        return {
            "source_page_url": search_url,
            "title": soup.title.get_text(strip=True) if soup.title else None,
            "license_name": license_name,
            "license_url": license_url,
            "refs": [
                {
                    "url": ref.url,
                    "kind": ref.kind.value,
                    "source": ref.source,
                    "alt": ref.alt,
                    "width": ref.width,
                    "height": ref.height,
                }
                for ref in refs
            ],
        }


def _mime_for(name: str) -> str:
    suffix = Path(name).suffix.lower()
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".mp4": "video/mp4",
        ".webm": "video/webm",
    }.get(suffix, "application/octet-stream")


def build_site_providers(
    settings: Settings,
    client: httpx.AsyncClient,
    registry: WebRegistry,
    provider_cfg,  # type: ignore[no-untyped-def]
) -> dict[str, SiteDiscoveryProvider]:
    providers: dict[str, SiteDiscoveryProvider] = {}
    for site in registry.sites:
        if not site.enabled:
            continue
        provider = SiteDiscoveryProvider(
            provider_cfg, settings, client, site=site, registry=registry
        )
        providers[provider.name] = provider
    return providers


def _child_main(manifest_path: str) -> int:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    results = scrape_pages(
        manifest["urls"],
        user_agent=manifest["user_agent"],
        respect_robots=manifest.get("respect_robots", True),
        timeout_s=manifest.get("timeout_s", 30.0),
        download_delay_s=manifest.get("download_delay_s", 1.0),
        allowed_domains=manifest.get("allowed_domains") or None,
    )
    out = Path(manifest["out"])
    with out.open("w", encoding="utf-8") as handle:
        for item in results:
            handle.write(json.dumps(item, default=str) + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover - subprocess entry point
    parser = argparse.ArgumentParser(description="Scrapy page extraction runner")
    parser.add_argument(_RUNNER_SENTINEL, dest="manifest", required=True)
    args = parser.parse_args()
    raise SystemExit(_child_main(args.manifest))
