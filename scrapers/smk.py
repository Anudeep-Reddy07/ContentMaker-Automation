"""SMK (National Gallery of Denmark) open-access provider.

Docs: https://api.smk.dk/api/v1/docs

Keyless, documented JSON API. Only records with ``public_domain == true`` are
accepted. Images are served from SMK's IIIF host, so a bounded thumbnail URL is
available without downloading the full TIFF-derived original.
"""

from __future__ import annotations

from typing import Any

from core.logging import get_logger
from core.schemas import MediaCandidate, MediaType
from scrapers.base import BaseProvider

logger = get_logger(__name__)


class SmkProvider(BaseProvider):
    name = "smk"
    supported_media_types = (MediaType.IMAGE,)

    async def search(
        self, query: str, *, limit: int, media_type: MediaType | None = None
    ) -> list[MediaCandidate]:
        if media_type == MediaType.VIDEO:
            return []
        params: dict[str, Any] = {
            "keys": query,
            "filters": "[has_image:true],[public_domain:true]",
            "offset": "0",
            "rows": str(min(max(limit, 1), 50)),
        }
        payload = await self._get_json(self.cfg.base_url.rstrip("/") + "/", params)
        candidates: list[MediaCandidate] = []
        for item in payload.get("items", []) or []:
            candidate = self._parse_item(item, query)
            if candidate is not None:
                candidates.append(candidate)
            if len(candidates) >= limit:
                break
        return candidates

    def _parse_item(self, item: dict[str, Any], query: str) -> MediaCandidate | None:
        if not item.get("public_domain"):
            return None
        image_url = item.get("image_thumbnail") or item.get("image_native")
        if not image_url:
            return None
        titles = item.get("titles") or []
        title = None
        if titles and isinstance(titles[0], dict):
            title = titles[0].get("title")
        production = item.get("production") or []
        creator = None
        if production and isinstance(production[0], dict):
            creator = production[0].get("creator")
        creation_date = None
        dates = item.get("production_date") or []
        if dates and isinstance(dates[0], dict):
            creation_date = dates[0].get("period") or dates[0].get("start")
        tags = [
            str(subject.get("name")) if isinstance(subject, dict) else str(subject)
            for subject in (item.get("content_subject") or [])
            if subject
        ]
        tags += [
            str(obj.get("name"))
            for obj in (item.get("object_names") or [])
            if isinstance(obj, dict) and obj.get("name")
        ]
        return self.build_candidate(
            media_url=image_url,
            media_type=MediaType.IMAGE,
            search_query=query,
            license_name="Public domain",
            license_url="https://creativecommons.org/publicdomain/mark/1.0/",
            creator=creator,
            title=title,
            description=item.get("object_names", [{}])[0].get("name")
            if item.get("object_names")
            else None,
            tags=tags[:12],
            preview_url=image_url,
            source_page_url=item.get("frontend_url") or item.get("object_url"),
            width=_int(item.get("image_width")),
            height=_int(item.get("image_height")),
            mime_type=item.get("image_mime_type") or "image/jpeg",
            id_hint=str(item.get("id") or item.get("object_number")),
            date=str(creation_date) if creation_date else None,
        )


def _int(value: Any) -> int | None:
    try:
        return int(float(value)) if value is not None else None
    except (TypeError, ValueError):
        return None
