"""Pixabay provider (optional, requires a free API key).

Docs: https://pixabay.com/api/docs/
Without ``PIXABAY_API_KEY`` the provider is skipped, never fatal.
"""

from __future__ import annotations

from typing import Any

from core.logging import get_logger
from core.schemas import MediaCandidate, MediaType
from scrapers.base import BaseProvider

logger = get_logger(__name__)

LICENSE_NAME = "Pixabay Content License"
LICENSE_URL = "https://pixabay.com/service/license-summary/"


class PixabayProvider(BaseProvider):
    name = "pixabay"

    async def search(
        self, query: str, *, limit: int, media_type: MediaType | None = None
    ) -> list[MediaCandidate]:
        api_key = self.cfg.api_key
        if not api_key:
            return []
        types = [media_type] if media_type else [MediaType.IMAGE, MediaType.VIDEO]
        results: list[MediaCandidate] = []
        for kind in types:
            endpoint = "/" if kind == MediaType.IMAGE else "/videos/"
            params = {
                "key": api_key,
                "q": query,
                "per_page": str(min(max(limit, 1), 30)),
                "page": "1",
                "safesearch": "true",
                "orientation": "horizontal",
            }
            if kind == MediaType.IMAGE:
                params["image_type"] = "photo"
            payload = await self._get_json(f"{self.cfg.base_url}{endpoint}", params)
            items = payload.get("hits", []) or []
            for item in items:
                candidate = (
                    self._parse_photo(item, query)
                    if kind == MediaType.IMAGE
                    else self._parse_video(item, query)
                )
                if candidate is not None:
                    results.append(candidate)
        return results[:limit]

    def _parse_photo(self, item: dict[str, Any], query: str) -> MediaCandidate | None:
        url = item.get("largeImageURL") or item.get("webformatURL")
        if not url:
            return None
        return self.build_candidate(
            media_url=url,
            media_type=MediaType.IMAGE,
            search_query=query,
            license_name=LICENSE_NAME,
            license_url=LICENSE_URL,
            creator=item.get("user"),
            title=None,
            tags=[t.strip() for t in (item.get("tags") or "").split(",") if t.strip()],
            preview_url=item.get("previewURL") or item.get("webformatURL"),
            source_page_url=item.get("pageURL"),
            width=item.get("imageWidth"),
            height=item.get("imageHeight"),
            mime_type="image/jpeg",
            id_hint=str(item.get("id") or url),
        )

    def _parse_video(self, item: dict[str, Any], query: str) -> MediaCandidate | None:
        videos = item.get("videos") or {}
        chosen = videos.get("medium") or videos.get("small") or videos.get("large")
        if not chosen or not chosen.get("url"):
            return None
        return self.build_candidate(
            media_url=chosen["url"],
            media_type=MediaType.VIDEO,
            search_query=query,
            license_name=LICENSE_NAME,
            license_url=LICENSE_URL,
            creator=item.get("user"),
            tags=[t.strip() for t in (item.get("tags") or "").split(",") if t.strip()],
            preview_url=(
                f"https://i.vimeocdn.com/video/{item['picture_id']}_640x360.jpg"
                if item.get("picture_id")
                else None
            ),
            source_page_url=item.get("pageURL"),
            width=chosen.get("width"),
            height=chosen.get("height"),
            duration=item.get("duration"),
            file_size=chosen.get("size"),
            mime_type="video/mp4",
            id_hint=str(item.get("id") or chosen["url"]),
        )
