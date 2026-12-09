"""Playwright-based rendering for pages that genuinely require JavaScript.

Browser automation is expensive (several hundred MB of browsers, seconds of
start-up), so it is used only when a site entry opts in with ``render_js: true``
and the registry allows it. Robots.txt is checked before navigation.
"""

from __future__ import annotations

from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from core.exceptions import ProviderError
from core.logging import get_logger

logger = get_logger(__name__)

DEFAULT_TIMEOUT_MS = 25_000


async def _robots_allows(url: str, user_agent: str, client: httpx.AsyncClient) -> bool:
    parts = urlsplit(url)
    robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"
    parser = RobotFileParser()
    try:
        response = await client.get(robots_url, timeout=10.0)
        if response.status_code >= 400:
            return True
        parser.parse(response.text.splitlines())
    except httpx.HTTPError:
        return True
    return parser.can_fetch(user_agent, url)


async def render_page(
    url: str,
    *,
    user_agent: str,
    allowed_domains: list[str],
    respect_robots: bool = True,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> str:
    """Render ``url`` with Chromium and return the resulting HTML."""
    host = (urlsplit(url).hostname or "").lower()
    if allowed_domains and not any(
        host == d.lower() or host.endswith("." + d.lower()) for d in allowed_domains
    ):
        raise ProviderError(f"playwright: domain {host!r} is not in the approved registry")

    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ProviderError(
            "playwright is not installed; run `uv run playwright install chromium`"
        ) from exc

    async with httpx.AsyncClient(
        headers={"User-Agent": user_agent}, follow_redirects=True
    ) as client:
        if respect_robots and not await _robots_allows(url, user_agent, client):
            raise ProviderError(f"playwright: robots.txt disallows {url}")

    browser = None
    try:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True, args=["--no-sandbox"])
            context = await browser.new_context(user_agent=user_agent, java_script_enabled=True)
            page = await context.new_page()
            await page.goto(url, wait_until="networkidle", timeout=timeout_ms)
            html = await page.content()
            return html
    except ProviderError:
        raise
    except Exception as exc:
        raise ProviderError(f"playwright: failed to render {url}", detail=str(exc)) from exc
    finally:
        if browser is not None:
            await browser.close()
