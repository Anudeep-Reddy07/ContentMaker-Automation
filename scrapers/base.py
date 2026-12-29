"""Common provider interface and shared HTTP behaviour.

Every provider returns normalized :class:`MediaCandidate` objects. Providers must
never raise out of :meth:`BaseProvider.search` in a way that kills the pipeline;
orchestration catches provider errors and isolates them, but providers are still
expected to raise the specific exceptions defined in ``core.exceptions``.
"""

from __future__ import annotations

import abc
import asyncio
import os
import time
from typing import Any

import httpx

from core.config import ProviderConfig, Settings
from core.exceptions import (
    ProviderAuthError,
    ProviderError,
    ProviderRateLimited,
    ProviderUnavailable,
)
from core.logging import get_logger, register_secret
from core.schemas import (
    DiscoveryMethod,
    LicenseInfo,
    LicenseStatus,
    MediaCandidate,
    MediaType,
    RejectionReason,
    stable_id,
)
from media.licensing import build_attribution, classify_license

logger = get_logger(__name__)


class BaseProvider(abc.ABC):
    """Abstract media provider."""

    name: str = "base"
    supported_media_types: tuple[MediaType, ...] = (MediaType.IMAGE, MediaType.VIDEO)

    def __init__(self, cfg: ProviderConfig, settings: Settings, client: httpx.AsyncClient) -> None:
        self.cfg = cfg
        self.settings = settings
        self.client = client
        if cfg.key_env:
            register_secret(os.environ.get(cfg.key_env))
        self._last_request_at = 0.0
        self._retry_at = 0.0

    # -- public API ------------------------------------------------------
    @abc.abstractmethod
    async def search(
        self,
        query: str,
        *,
        limit: int,
        media_type: MediaType | None = None,
    ) -> list[MediaCandidate]:
        """Search the provider and return normalized candidates."""

    @property
    def requires_key(self) -> bool:
        return self.cfg.requires_key

    @property
    def usable(self) -> bool:
        return self.cfg.usable

    @property
    def timeout_s(self) -> float:
        return self.settings.discovery.provider_timeout_s

    @property
    def max_queries(self) -> int | None:
        return self.cfg.max_queries

    # -- HTTP helpers ----------------------------------------------------
    async def _throttle(self) -> None:
        if self.cfg.min_interval_s <= 0:
            return
        elapsed = time.monotonic() - self._last_request_at
        wait = self.cfg.min_interval_s - elapsed
        if wait > 0:
            await asyncio.sleep(wait)
        self._last_request_at = time.monotonic()

    async def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """Request with bounded retries, backoff and 429 handling."""
        http = self.settings.http
        attempts = max(1, http.retries + 1)
        last_error: Exception | None = None

        for attempt in range(attempts):
            remaining = self._retry_at - time.monotonic()
            if remaining > 0:
                raise ProviderRateLimited(
                    f"{self.name}: provider cooldown", retry_after_s=remaining
                )
            await self._throttle()
            try:
                response = await self.client.request(
                    method, url, timeout=httpx.Timeout(self.timeout_s), **kwargs
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                logger.warning("%s: transport error on %s (%s)", self.name, url, exc)
                if attempt + 1 < attempts:
                    await asyncio.sleep(http.backoff_base_s ** (attempt + 1))
                    continue
                raise ProviderUnavailable(
                    f"{self.name}: network failure for {url}", detail=str(exc)
                ) from exc

            if response.status_code == 429 or response.status_code == 503:
                retry_after = _parse_retry_after(response.headers.get("retry-after"))
                if retry_after and (
                    retry_after > http.max_retry_after_s or retry_after >= self.timeout_s
                ):
                    # A truncated wait fires too early and consumes the next
                    # query's deadline too. Yield to other providers instead.
                    self._retry_at = time.monotonic() + retry_after
                    raise ProviderRateLimited(
                        f"{self.name}: HTTP {response.status_code}, provider cooldown",
                        retry_after_s=retry_after,
                    )
                if attempt + 1 < attempts:
                    delay = min(
                        retry_after
                        if retry_after is not None
                        else http.backoff_base_s ** (attempt + 1),
                        http.max_retry_after_s,
                    )
                    logger.warning(
                        "%s: rate limited (HTTP %s), retrying in %.1fs",
                        self.name,
                        response.status_code,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise ProviderRateLimited(
                    f"{self.name}: rate limited (HTTP {response.status_code})",
                    retry_after_s=retry_after,
                )

            if response.status_code in (401, 403):
                raise ProviderAuthError(
                    f"{self.name}: access denied (HTTP {response.status_code})",
                    detail="anonymous access may be rate limited or blocked",
                )

            if response.status_code >= 500:
                if attempt + 1 < attempts:
                    await asyncio.sleep(http.backoff_base_s ** (attempt + 1))
                    continue
                raise ProviderUnavailable(
                    f"{self.name}: server error (HTTP {response.status_code})"
                )

            if response.status_code >= 400:
                raise ProviderError(
                    f"{self.name}: HTTP {response.status_code} for {url}",
                    detail=response.text[:300],
                )
            return response

        raise ProviderUnavailable(f"{self.name}: exhausted retries", detail=str(last_error))

    async def _get_json(self, url: str, params: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        response = await self._request("GET", url, params=params, **kwargs)
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderError(f"{self.name}: invalid JSON response from {url}") from exc

    # -- candidate helpers ----------------------------------------------
    def build_candidate(
        self,
        *,
        media_url: str,
        media_type: MediaType,
        search_query: str,
        license_name: str | None = None,
        license_url: str | None = None,
        creator: str | None = None,
        title: str | None = None,
        description: str | None = None,
        tags: list[str] | None = None,
        preview_url: str | None = None,
        source_page_url: str | None = None,
        width: int | None = None,
        height: int | None = None,
        duration: float | None = None,
        file_size: int | None = None,
        mime_type: str | None = None,
        id_hint: str | None = None,
        license_override: LicenseInfo | None = None,
        discovery_method: DiscoveryMethod = DiscoveryMethod.MEDIA_API,
        date: str | None = None,
    ) -> MediaCandidate:
        decision = None
        if license_override is None:
            decision = classify_license(license_name, license_url)
            license_info = LicenseInfo(
                license_name=decision.license_name,
                license_url=decision.license_url,
                creator=creator,
                status=decision.status,
                requires_attribution=decision.requires_attribution,
                reason=decision.reason,
                evidence=f"{self.name} asset metadata",
                attribution_text=build_attribution(
                    creator=creator,
                    license_name=decision.license_name,
                    license_url=decision.license_url,
                    source_page_url=source_page_url,
                    provider=self.name,
                    title=title,
                ),
            )
        else:
            license_info = license_override

        candidate = MediaCandidate(
            candidate_id=stable_id(self.name, id_hint or media_url),
            provider=self.name,
            media_type=media_type,
            discovery_method=discovery_method,
            title=_clean_text(title),
            date=_clean_text(date, limit=120),
            description=_clean_text(description),
            tags=[t for t in (tags or []) if t][:24],
            media_url=media_url,
            preview_url=preview_url,
            source_page_url=source_page_url,
            creator=_clean_text(creator),
            license_name=license_info.license_name,
            license_url=license_info.license_url,
            attribution_text=license_info.attribution_text,
            license_status=license_info.status,
            width=width,
            height=height,
            duration=duration,
            file_size=file_size,
            mime_type=mime_type,
            search_query=search_query,
            license_info=license_info,
        )
        # Cheap eligibility gate applied as early as possible.
        if candidate.license_status != LicenseStatus.VERIFIED:
            reason = (
                RejectionReason.LICENSE_INCOMPATIBLE
                if candidate.license_status == LicenseStatus.INCOMPATIBLE
                else RejectionReason.LICENSE_UNKNOWN
            )
            candidate.decision = None
            candidate.add_rejection(reason, license_info.reason)
        return candidate


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _clean_text(value: str | None, limit: int = 600) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).split())
    if not text:
        return None
    return text[:limit]
