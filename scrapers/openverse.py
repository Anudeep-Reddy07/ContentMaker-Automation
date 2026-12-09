"""Openverse provider (api.openverse.org, no key required).

Docs: https://api.openverse.org/v1/
Anonymous access is rate limited; HTTP 401/403/429 is surfaced as a provider
error and never crashes the run.
"""

from __future__ import annotations

from typing import Any

from core.logging import get_logger
from core.schemas import MediaCandidate, MediaType
from scrapers.base import BaseProvider

logger = get_logger(__name__)

#: Only these licenses are requested from the API (commercial reuse allowed).
ACCEPTED_LICENSES = ("cc0", "pdm", "by")


def _license_display(license_code: str | None, version: str | None) -> str | None:
    if not license_code:
        return None
    code = license_code.lower()
    if code == "cc0":
        return f"CC0 {version}".strip()
    if code == "pdm":
        return "Public Domain Mark 1.0"
    if code == "by":
        return f"CC BY {version}".strip()
    return f"{code.upper()} {version or ''}".strip()


class OpenverseProvider(BaseProvider):
    name = "openverse"

    #: Openverse exposes ``/v1/images/`` and ``/v1/audio/`` only; there is no video
    #: endpoint (verified against the live API). Video support is therefore not
    #: claimed for this provider.
    supported_media_types = (MediaType.IMAGE,)

    async def search(
        self, query: str, *, limit: int, media_type: MediaType | None = None
    ) -> list[MediaCandidate]:
        if media_type == MediaType.VIDEO:
            return []
        params = {
            "q": query,
            "page": "1",
            "page_size": str(min(max(limit, 1), 50)),
            "license": ",".join(ACCEPTED_LICENSES),
            "mature": "false",
        }
        payload = await self._get_json(f"{self.cfg.base_url}/images/", params)
        results: list[MediaCandidate] = []
        for item in payload.get("results", []) or []:
            candidate = self._parse_item(item, MediaType.IMAGE, query)
            if candidate is not None:
                results.append(candidate)
        return results[:limit]

    def _parse_item(
        self, item: dict[str, Any], kind: MediaType, query: str
    ) -> MediaCandidate | None:
        url = item.get("url")
        if not url:
            return None
        tags = [
            t.get("name") for t in (item.get("tags") or []) if isinstance(t, dict) and t.get("name")
        ]
        duration = None
        if kind == MediaType.VIDEO:
            raw = item.get("duration")
            if isinstance(raw, (int, float)) and raw > 0:
                duration = raw / 1000.0 if raw > 1000 else float(raw)

        return self.build_candidate(
            media_url=url,
            media_type=kind,
            search_query=query,
            license_name=_license_display(item.get("license"), item.get("license_version")),
            license_url=item.get("license_url"),
            creator=item.get("creator"),
            title=item.get("title"),
            description=item.get("description"),
            tags=[t for t in tags if t],
            preview_url=item.get("thumbnail"),
            source_page_url=item.get("foreign_landing_url"),
            width=item.get("width"),
            height=item.get("height"),
            duration=duration,
            file_size=item.get("filesize"),
            mime_type=_mime_from_filetype(item.get("filetype")),
            id_hint=item.get("id") or url,
        )


def _mime_from_filetype(filetype: str | None) -> str | None:
    if not filetype:
        return None
    value = filetype.lower().lstrip(".")
    mapping = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "webp": "image/webp",
        "gif": "image/gif",
        "mp4": "video/mp4",
        "webm": "video/webm",
        "mov": "video/quicktime",
    }
    return mapping.get(value)
