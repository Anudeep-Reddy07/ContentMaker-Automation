"""Observable, polite access to public research APIs (no proxy/identity rotation)."""

import asyncio

import httpx

from core.logging import redact

WIKI = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "ContentMakerResearch/0.2 (https://github.com/Anudeep-Reddy07/ContentMaker-Automation)"


def failure(exc, endpoint=""):
    if isinstance(exc, httpx.HTTPStatusError):
        response = exc.response
        return dict(
            endpoint=str(response.url),
            status=response.status_code,
            reason=redact(response.text[:500]),
            kind="http",
        )
    return dict(
        endpoint=endpoint, status=None, kind=type(exc).__name__, reason=redact(str(exc)[:500])
    )


class Wikipedia:
    def __init__(self, client):
        self.client = client
        self.events = []
        self.disabled = False
        self.lock = asyncio.Lock()

    async def query(self, **params):
        async with self.lock:
            if self.disabled:
                raise RuntimeError(
                    "Wikipedia API unavailable this run; using permitted independent sources"
                )
            for attempt in range(2):
                try:
                    response = await self.client.get(
                        WIKI,
                        params={"format": "json", "formatversion": 2, **params},
                        headers={"User-Agent": USER_AGENT},
                        timeout=25,
                    )
                    response.raise_for_status()
                    data = response.json()
                    if "error" in data:
                        self.events.append(
                            dict(
                                endpoint=str(response.url),
                                status=200,
                                kind="api",
                                reason=data["error"],
                            )
                        )
                        raise ValueError("Wikipedia API error: " + str(data["error"]))
                    return data
                except (httpx.HTTPError, ValueError) as exc:
                    event = failure(exc, WIKI)
                    self.events.append(event)
                    if event["status"] in {401, 403}:
                        self.disabled = True
                        raise
                    if (
                        event["status"] == 429
                        or (event["status"] or 0) >= 500
                        or isinstance(exc, httpx.TransportError)
                    ):
                        if attempt == 0:
                            raw = getattr(exc, "response", None)
                            delay = raw.headers.get("retry-after", "2") if raw is not None else "2"
                            try:
                                delay = float(delay)
                            except ValueError:
                                delay = 2
                            if 0 <= delay <= 20:
                                await asyncio.sleep(delay)
                                continue
                        self.disabled = True
                    raise
