"""Use returned image URLs and register downloads only for selected photographs."""

from urllib.parse import urlsplit

from core.schemas import MediaType
from scrapers.base import BaseProvider


class UnsplashProvider(BaseProvider):
    name = "unsplash"

    async def search(self, query, *, limit, media_type=None):
        if media_type == MediaType.VIDEO or not self.cfg.api_key:
            return []
        result = await self._get_json(
            "https://api.unsplash.com/search/photos",
            {"query": query, "per_page": min(limit, 30), "content_filter": "high"},
            headers={"Authorization": "Client-ID " + self.cfg.api_key},
        )
        candidates = []
        for photo in result.get("results", []):
            url = photo.get("urls", {}).get("regular", "")
            links = photo.get("links", {})
            location = links.get("download_location", "")
            user = photo.get("user", {})
            if (
                photo.get("premium")
                or photo.get("plus")
                or not user.get("name")
                or not links.get("html")
                or urlsplit(url).netloc != "images.unsplash.com"
                or urlsplit(location).netloc != "api.unsplash.com"
            ):
                continue
            asset = self.build_candidate(
                media_url=url,
                media_type=MediaType.IMAGE,
                search_query=query,
                license_name="Unsplash License",
                license_url="https://unsplash.com/license",
                creator=user["name"],
                title=photo.get("alt_description") or photo.get("description"),
                source_page_url=links["html"] + "?utm_source=contentmaker&utm_medium=referral",
                id_hint=photo["id"],
            )
            asset.download_location = location
            candidates.append(asset)
        return candidates[:limit]


async def register_download(client, asset, key):
    url = urlsplit(asset.download_location or "")
    if (
        not key
        or url.scheme != "https"
        or url.netloc != "api.unsplash.com"
        or not url.path.startswith("/photos/")
        or not url.path.endswith("/download")
    ):
        raise ValueError("invalid Unsplash tracking reference")
    response = await client.get(
        asset.download_location,
        headers={"Authorization": "Client-ID " + key},
        follow_redirects=False,
    )
    if response.status_code != 200:
        raise ValueError("Unsplash tracking unavailable")
