"""NASA Image and Video Library provider (images-api.nasa.gov, no key required).

Docs: https://images-api.nasa.gov/

Licensing policy implemented here is deliberately narrow:

* Images are treated as public domain US Government works unless the item
  metadata contains third-party / rights markers (ESA, university credit,
  copyright notices, wire services, logos). Such items are marked unverified.
* Videos are marked unverified by default (``video_license_policy: unverified``)
  because NASA video products routinely include third-party footage and music
  that are not covered by NASA's public-domain release.
"""

from __future__ import annotations

import asyncio
from typing import Any

from core.logging import get_logger
from core.schemas import LicenseInfo, LicenseStatus, MediaCandidate, MediaType
from media.licensing import build_attribution
from scrapers.base import BaseProvider

logger = get_logger(__name__)

_THIRD_PARTY_MARKERS = (
    "copyright",
    "©",
    "all rights reserved",
    "getty",
    "reuters",
    "associated press",
    "afp",
    "esa/",
    " esa",
    "european space agency",
    "university",
    "jaxa",
    "cnes",
    "isro",
)


class NasaProvider(BaseProvider):
    name = "nasa"

    async def search(
        self, query: str, *, limit: int, media_type: MediaType | None = None
    ) -> list[MediaCandidate]:
        if media_type == MediaType.IMAGE:
            media_filter = "image"
        elif media_type == MediaType.VIDEO:
            media_filter = "video"
        else:
            media_filter = "image,video"
        params = {
            "q": query,
            "media_type": media_filter,
            "page": "1",
            "page_size": str(min(max(limit, 1), 50)),
        }
        payload = await self._get_json(f"{self.cfg.base_url}/search", params)
        items = payload.get("collection", {}).get("items", []) or []

        candidates: list[MediaCandidate] = []
        semaphore = asyncio.Semaphore(4)

        async def guard(item: dict[str, Any]) -> MediaCandidate | None:
            async with semaphore:
                return self._parse_item(item, query, media_type)

        parsed = await asyncio.gather(*(guard(item) for item in items), return_exceptions=True)
        for result in parsed:
            if isinstance(result, BaseException):
                logger.warning("nasa: failed to parse item: %s", result)
                continue
            if result is not None:
                candidates.append(result)
        return candidates[:limit]

    def _parse_item(
        self, item: dict[str, Any], query: str, media_type: MediaType | None
    ) -> MediaCandidate | None:
        data_list = item.get("data") or []
        if not data_list:
            return None
        data = data_list[0]
        kind_raw = (data.get("media_type") or "").lower()
        if kind_raw == "image":
            kind = MediaType.IMAGE
        elif kind_raw == "video":
            kind = MediaType.VIDEO
        else:
            return None
        if media_type is not None and kind != media_type:
            return None

        links = item.get("links") or []
        canonical = next((lnk for lnk in links if lnk.get("rel") == "canonical"), None)
        preview = next((lnk for lnk in links if lnk.get("rel") == "preview"), None)
        if kind == MediaType.VIDEO:
            asset = next(
                (lnk for lnk in links if lnk.get("render") in {"video", "mp4"}),
                canonical,
            )
        else:
            asset = canonical or (links[0] if links else None)
        if not asset or not asset.get("href"):
            return None

        title = data.get("title")
        description = data.get("description")
        creator = data.get("secondary_creator") or data.get("center") or "NASA"
        license_info = self._license_info(kind, data, description, title, creator)

        return self.build_candidate(
            media_url=asset["href"],
            media_type=kind,
            search_query=query,
            preview_url=preview.get("href") if preview else asset["href"],
            source_page_url=f"https://images.nasa.gov/details-{data.get('nasa_id', '')}",
            title=title,
            description=description,
            tags=list(data.get("keywords") or [])[:12],
            creator=creator,
            width=asset.get("width"),
            height=asset.get("height"),
            mime_type="video/mp4" if kind == MediaType.VIDEO else "image/jpeg",
            id_hint=data.get("nasa_id") or asset["href"],
            license_override=license_info,
        )

    def _license_info(
        self,
        kind: MediaType,
        data: dict[str, Any],
        description: str | None,
        title: str | None,
        creator: str | None,
    ) -> LicenseInfo:
        keywords = data.get("keywords")
        if isinstance(keywords, list):
            keyword_text = " ".join(str(k) for k in keywords)
        else:
            keyword_text = str(keywords or "")
        haystack = " ".join(
            str(part)
            for part in (data.get("secondary_creator"), description, title, keyword_text)
            if part
        ).lower()
        has_third_party = any(marker in haystack for marker in _THIRD_PARTY_MARKERS)

        if (
            kind == MediaType.VIDEO
            and getattr(self.cfg, "video_license_policy", "unverified") != "public_domain"
        ):
            status = LicenseStatus.UNVERIFIED
            reason = (
                "NASA videos may embed third-party footage or music; the item metadata does "
                "not establish reuse rights for this specific asset"
            )
            name = "NASA media (unverified for video reuse)"
        elif has_third_party:
            status = LicenseStatus.UNVERIFIED
            reason = "item metadata mentions third-party rights holders"
            name = "NASA media with third-party elements"
        else:
            status = LicenseStatus.VERIFIED
            reason = "NASA-produced image, public domain US Government work"
            name = "NASA Public Domain (US Government work)"

        return LicenseInfo(
            license_name=name,
            license_url="https://www.nasa.gov/nasa-brand-center/images-and-media/",
            creator=creator,
            status=status,
            requires_attribution=False,
            reason=reason,
            evidence="nasa images-api item metadata",
            attribution_text=build_attribution(
                creator=creator,
                license_name=name,
                license_url="https://www.nasa.gov/nasa-brand-center/images-and-media/",
                source_page_url=None,
                provider="nasa",
                title=title,
            ),
        )
