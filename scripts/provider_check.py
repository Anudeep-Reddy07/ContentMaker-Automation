"""Probe optional provider connectivity without logging headers, URLs or raw results."""

import asyncio
import json
import os
from pathlib import Path

import httpx

from core.config import load_config
from core.schemas import LicenseStatus
from scrapers import build_providers


async def main():
    cfg = load_config()
    report = {}
    async with httpx.AsyncClient(timeout=20, follow_redirects=False) as client:
        providers = build_providers(cfg.settings, client, cfg)
        for name in ["pexels", "unsplash", "giphy"]:
            try:
                if name == "giphy":
                    response = await client.get(
                        "https://api.giphy.com/v1/gifs/search",
                        params={
                            "api_key": os.environ["GIPHY_API_KEY"],
                            "q": "ocean",
                            "limit": 3,
                            "rating": "g",
                        },
                    )
                    report[name] = dict(
                        status=response.status_code,
                        returned=len(response.json().get("data", [])),
                        eligible=0,
                        reason="No transferable video publication rights established",
                    )
                else:
                    found = await providers[name].search("ocean", limit=6)
                    report[name] = dict(
                        returned=len(found),
                        eligible=sum(x.license_status == LicenseStatus.VERIFIED for x in found),
                        videos=sum(x.media_type == "video" for x in found),
                    )
            except Exception as e:
                report[name] = {"error": type(e).__name__}
    Path("provider_check.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
