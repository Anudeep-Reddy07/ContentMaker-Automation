"""Wikimedia Commons provider (MediaWiki action API, no key required).

Docs: https://commons.wikimedia.org/w/api.php?action=help&modules=query+imageinfo

Commons hosts media under many license templates. Licensing is decided per file
from ``extmetadata``; a file with no recognisable license is rejected.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

from core.exceptions import ProviderUnavailable
from core.logging import get_logger
from core.schemas import MediaCandidate, MediaType
from scrapers.base import BaseProvider

logger = get_logger(__name__)

IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp", "image/gif"}
VIDEO_MIMES = {"video/webm", "video/ogg", "video/mp4", "application/ogg"}

_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(value: str) -> str:
    return " ".join(_TAG_RE.sub(" ", value).split())


def _meta(extmetadata: dict[str, Any], key: str) -> str | None:
    entry = extmetadata.get(key)
    if not isinstance(entry, dict):
        return None
    raw = entry.get("value")
    if raw is None:
        return None
    text = _strip_html(str(raw)).strip()
    return text or None


class WikimediaProvider(BaseProvider):
    name = "wikimedia"

    async def search(
        self, query: str, *, limit: int, media_type: MediaType | None = None
    ) -> list[MediaCandidate]:
        # Commons search is text ranked; without a filetype clause a video query
        # returns mostly still images which are then filtered out, so video
        # retrieval effectively returned nothing (found in Phase 1.1).
        if media_type is None and limit >= 2:
            # Reserve an explicit video query even when still images fill the first page.
            videos = await self.search(query, limit=max(1, limit // 3), media_type=MediaType.VIDEO)
            photos = await self.search(query, limit=limit - len(videos), media_type=MediaType.IMAGE)
            return videos + photos
        search_terms = query
        if media_type == MediaType.VIDEO:
            search_terms = f"{query} filetype:video"
        elif media_type == MediaType.IMAGE:
            search_terms = f"{query} filetype:bitmap"
        params = {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "generator": "search",
            "gsrsearch": search_terms,
            "gsrnamespace": "6",
            "gsrlimit": str(min(max(limit, 1), 50)),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata|user",
            "iiurlwidth": "800",
        }
        payload = await self._get_json(self.cfg.base_url, params)
        if payload.get("error"):
            raise ProviderUnavailable("Wikimedia search unavailable")
        pages = payload.get("query", {}).get("pages", []) or []
        candidates: list[MediaCandidate] = []
        for page in pages:
            candidate = self._parse_page(page, query, media_type)
            if candidate is not None:
                candidates.append(candidate)
        logger.debug("wikimedia: %d/%d items usable for %r", len(candidates), len(pages), query)
        return candidates[:limit]

    def _parse_page(
        self, page: dict[str, Any], query: str, media_type: MediaType | None
    ) -> MediaCandidate | None:
        infos = page.get("imageinfo") or []
        if not infos:
            return None
        info = infos[0]
        mime = (info.get("mime") or "").lower()
        if mime == "application/ogg":
            # Commons reports Theora videos (.ogv) as application/ogg; the
            # downloader validates the same normalised MIME after sniffing.
            mime = "video/ogg"
        if mime in IMAGE_MIMES:
            kind = MediaType.IMAGE
        elif mime in VIDEO_MIMES:
            kind = MediaType.VIDEO
        else:
            return None  # PDF/SVG/TIFF/DjVu and friends are out of scope
        if media_type is not None and kind != media_type:
            return None

        url = info.get("url")
        if not url:
            return None

        ext = info.get("extmetadata") or {}
        title = page.get("title") or ""
        title = re.sub(r"^File:", "", title)
        title = re.sub(r"\.(jpe?g|png|webp|gif|webm|ogv|ogg|mp4)$", "", title, flags=re.I)

        license_short = _meta(ext, "LicenseShortName")
        license_url = _meta(ext, "LicenseUrl")
        usage_terms = _meta(ext, "UsageTerms")
        attribution_required = _meta(ext, "AttributionRequired")
        copyrighted = _meta(ext, "Copyrighted")
        artist = _meta(ext, "Artist") or _meta(ext, "Credit") or info.get("user")
        description = _meta(ext, "ImageDescription")
        categories = _meta(ext, "Categories") or ""

        if license_short is None and usage_terms:
            license_short = usage_terms
        if license_short is None and copyrighted and copyrighted.lower() == "true":
            license_short = "All rights reserved"
        # A Commons public-domain declaration often has no external deed.
        # Retain the individual file's rights statement as its evidence.
        page_url = info.get("descriptionurl") or ""
        if (
            not license_url
            and (license_short or "").casefold() == "public domain"
            and (copyrighted or "").casefold() == "false"
            and urlsplit(page_url).hostname == "commons.wikimedia.org"
            and page_url.startswith("https://commons.wikimedia.org/wiki/File:")
        ):
            license_url = page_url + "#Licensing"

        candidate = self.build_candidate(
            media_url=url,
            media_type=kind,
            search_query=query,
            license_name=license_short,
            license_url=license_url,
            creator=artist,
            title=title or _meta(ext, "ObjectName"),
            description=description,
            tags=[c for c in categories.split("|") if c][:12],
            preview_url=info.get("thumburl") or url,
            source_page_url=info.get("descriptionurl"),
            width=info.get("width"),
            height=info.get("height"),
            duration=_float(info.get("duration")),
            file_size=info.get("size"),
            mime_type=mime,
            id_hint=page.get("title") or url,
        )
        if (
            attribution_required
            and attribution_required.lower() == "true"
            and candidate.license_info is not None
        ):
            candidate.license_info.requires_attribution = True
        return candidate


class SpeciesImages(WikimediaProvider):
    """One file metadata request for a binomial given by the source article."""

    def __init__(self, cfg, settings, client, species):
        super().__init__(cfg, settings, client)
        self.species = species

    async def search(self, query, *, limit, media_type=None):
        if media_type == MediaType.VIDEO or not re.fullmatch(r"[A-Z][a-z]+ [a-z]+", self.species):
            return []
        response = await self._get_json(
            self.cfg.base_url,
            dict(
                action="query",
                format="json",
                formatversion="2",
                generator="categorymembers",
                gcmtitle=f"Category:{self.species}",
                gcmtype="file",
                gcmlimit=48,
                prop="imageinfo",
                iiprop="url|size|mime|extmetadata|user",
                iiurlwidth="800",
            ),
        )
        if response.get("error"):
            raise ProviderUnavailable("Commons species index unavailable")
        return [
            item
            for row in response.get("query", {}).get("pages", [])
            if (item := self._parse_page(row, query, MediaType.IMAGE)) and item.license_url
        ][:limit]


class ArticleImages(WikimediaProvider):
    """Fetch file leads tied to a particular event, not a general place search."""

    def __init__(self, cfg, settings, client, title):
        super().__init__(cfg, settings, client)
        self.title = title

    @property
    def max_queries(self):
        return 1

    async def search(self, query, *, limit, media_type=None):
        if media_type == MediaType.VIDEO:
            return []
        options = dict(action="query", format="json", formatversion="2")
        page = await self._get_json(
            "https://en.wikipedia.org/w/api.php",
            dict(options, prop="images", titles=self.title, imlimit=50),
        )
        if page.get("error"):
            raise ProviderUnavailable("Article image index unavailable")
        names = [
            image["title"]
            for row in page.get("query", {}).get("pages", [])
            for image in row.get("images", [])
            if re.fullmatch(r"File:[^|]+\.(?:jpe?g|png|webp)", image.get("title", ""), re.I)
        ]
        if not names:
            return []
        response = await self._get_json(
            self.cfg.base_url,
            dict(
                options,
                titles="|".join(names[:24]),
                prop="imageinfo",
                iiprop="url|size|mime|extmetadata|user",
                iiurlwidth="800",
            ),
        )
        if response.get("error"):
            raise ProviderUnavailable("Commons file records unavailable")
        candidates = [
            item
            for row in response.get("query", {}).get("pages", [])
            if (item := self._parse_page(row, query, MediaType.IMAGE)) and item.license_url
        ]
        return candidates[:limit]


def _float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
