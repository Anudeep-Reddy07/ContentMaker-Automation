"""Cleveland Museum of Art open-access provider (documented, keyless API).

Docs: https://openaccess-api.clevelandart.org/

Only records whose ``share_license_status`` is exactly ``CC0`` are accepted.
"""

from __future__ import annotations

from typing import Any

from core.logging import get_logger
from core.schemas import MediaCandidate, MediaType
from scrapers.base import BaseProvider

logger = get_logger(__name__)


class ClevelandProvider(BaseProvider):
    name = "cleveland"
    supported_media_types = (MediaType.IMAGE,)

    async def search(
        self, query: str, *, limit: int, media_type: MediaType | None = None
    ) -> list[MediaCandidate]:
        if media_type == MediaType.VIDEO:
            return []
        params: dict[str, Any] = {
            "q": query,
            "cc0": "1",
            "has_image": "1",
            "limit": str(min(max(limit, 1), 50)),
            "skip": "0",
        }
        payload = await self._get_json(f"{self.cfg.base_url}/artworks/", params)
        candidates: list[MediaCandidate] = []
        for item in payload.get("data", []) or []:
            candidate = self._parse_item(item, query)
            if candidate is not None:
                candidates.append(candidate)
            if len(candidates) >= limit:
                break
        return candidates

    def _parse_item(self, item: dict[str, Any], query: str) -> MediaCandidate | None:
        if (item.get("share_license_status") or "").upper() != "CC0":
            return None
        images = item.get("images") or {}
        web = images.get("web") or {}
        url = web.get("url")
        if not url:
            return None
        creators = item.get("creators") or []
        creator = None
        if creators and isinstance(creators[0], dict):
            creator = creators[0].get("description") or creators[0].get("name")
        return self.build_candidate(
            media_url=url,
            media_type=MediaType.IMAGE,
            search_query=query,
            license_name="CC0 1.0",
            license_url="https://creativecommons.org/publicdomain/zero/1.0/",
            creator=creator,
            title=item.get("title"),
            description=item.get("type") or item.get("technique"),
            tags=[str(tag) for tag in (item.get("culture") or [])][:12]
            if isinstance(item.get("culture"), list)
            else None,
            preview_url=(images.get("print") or {}).get("url") or url,
            source_page_url=item.get("url"),
            width=_int(web.get("width")),
            height=_int(web.get("height")),
            mime_type="image/jpeg",
            id_hint=f"cleveland-{item.get('id')}",
            date=item.get("creation_date"),
        )


def _int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
