"""Pexels provider (optional, requires a free API key).

Docs: https://www.pexels.com/api/documentation/
Without ``PEXELS_API_KEY`` the provider is skipped, never fatal.
"""

from __future__ import annotations

from typing import Any

from core.logging import get_logger
from core.schemas import MediaCandidate, MediaType
from scrapers.base import BaseProvider

logger = get_logger(__name__)

LICENSE_NAME = "Pexels License"
LICENSE_URL = "https://www.pexels.com/license/"


class PexelsProvider(BaseProvider):
    name = "pexels"

    async def search(
        self, query: str, *, limit: int, media_type: MediaType | None = None
    ) -> list[MediaCandidate]:
        api_key = self.cfg.api_key
        if not api_key:
            return []
        headers = {"Authorization": api_key}
        types = [media_type] if media_type else [MediaType.IMAGE, MediaType.VIDEO]
        results: list[MediaCandidate] = []
        for kind in types:
            endpoint = "/v1/search" if kind == MediaType.IMAGE else "/videos/search"
            params = {
                "query": query,
                "per_page": str(min(max(limit, 1), 30)),
                "page": "1",
            }
            payload = await self._get_json(
                f"{self.cfg.base_url}{endpoint}", params, headers=headers
            )
            items = payload.get("photos" if kind == MediaType.IMAGE else "videos", []) or []
            for item in items:
                candidate = (
                    self._parse_photo(item, query)
                    if kind == MediaType.IMAGE
                    else self._parse_video(item, query)
                )
                if candidate is not None:
                    results.append(candidate)
        if media_type is None:
            photos = [c for c in results if c.media_type == MediaType.IMAGE]
            videos = [c for c in results if c.media_type == MediaType.VIDEO]
            results = [pool[i] for i in range(limit) for pool in (videos, photos) if i < len(pool)]
        return results[:limit]

    def _parse_photo(self, item: dict[str, Any], query: str) -> MediaCandidate | None:
        src = item.get("src") or {}
        url = src.get("original") or src.get("large2x")
        if not url:
            return None
        return self.build_candidate(
            media_url=url,
            media_type=MediaType.IMAGE,
            search_query=query,
            license_name=LICENSE_NAME,
            license_url=LICENSE_URL,
            creator=item.get("photographer"),
            title=item.get("alt"),
            preview_url=src.get("medium") or src.get("small"),
            source_page_url=item.get("url"),
            width=item.get("width"),
            height=item.get("height"),
            mime_type="image/jpeg",
            id_hint=str(item.get("id") or url),
        )

    def _parse_video(self, item: dict[str, Any], query: str) -> MediaCandidate | None:
        files = item.get("video_files") or []
        mp4s = [f for f in files if (f.get("file_type") == "video/mp4")]
        if not mp4s:
            return None

        # Preserve useful crop detail without defaulting to a 4K source.
        def format_cost(f):
            w, h = f.get("width") or 0, f.get("height") or 0
            return (
                max(w, h) > 2048 or min(w, h) < 480,
                abs(max(w, h) - 1920),
                abs(w / max(1, h) - 9 / 16),
            )

        chosen = min((f for f in mp4s if f.get("link")), key=format_cost, default=None)
        if not chosen:
            return None
        url = chosen.get("link")
        if not url:
            return None
        candidate = self.build_candidate(
            media_url=url,
            media_type=MediaType.VIDEO,
            search_query=query,
            license_name=LICENSE_NAME,
            license_url=LICENSE_URL,
            creator=(item.get("user") or {}).get("name"),
            title=None,
            preview_url=item.get("image"),
            source_page_url=item.get("url"),
            width=chosen.get("width"),
            height=chosen.get("height"),
            duration=item.get("duration"),
            mime_type="video/mp4",
            id_hint=str(item.get("id") or url),
        )
        # A 1080p rendition may exceed the existing per-asset byte cap.
        # Keep one alternative HD rendition of this same licensed clip.
        longest = max(chosen.get("width") or 0, chosen.get("height") or 0)
        fallback = [
            f
            for f in mp4s
            if f.get("link")
            and f["link"] != url
            and min(f.get("width") or 0, f.get("height") or 0) >= 720
            and max(f["width"], f["height"]) < longest
        ]
        if fallback:
            candidate.smaller_mp4 = min(fallback, key=format_cost)["link"]
        return candidate
