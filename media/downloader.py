"""Secure, bounded media downloading.

Safety properties enforced here:

* only http/https
* DNS resolution is checked so private, loopback, link-local and reserved
  addresses are refused (SSRF protection)
* every redirect hop is re-validated
* streaming with hard byte caps (no full-file memory reads)
* content-type and magic-byte validation before the file is accepted
* predictable, sanitised filenames derived from the content hash
* partial files are removed on failure
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import socket
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from core.config import Settings
from core.exceptions import DownloadError, UnsafeURLError
from core.logging import get_logger
from core.schemas import MediaType
from media.validator import extension_for_mime, sniff_mime

logger = get_logger(__name__)

_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
}

EXTENSION_FALLBACK = {MediaType.IMAGE: ".jpg", MediaType.VIDEO: ".mp4"}


@dataclass
class DownloadResult:
    path: Path
    url: str
    mime_type: str
    size_bytes: int
    sha256: str


def _retry_after_seconds(value: str | None) -> float | None:
    try:
        seconds = float((value or "").strip())
    except ValueError:
        return None
    return max(0.0, seconds)


def _normalize_mime(value: str | None) -> str:
    mime = (value or "").split(";")[0].strip().lower()
    aliases = {
        "image/jpg": "image/jpeg",
        "image/pjpeg": "image/jpeg",
        "video/x-m4v": "video/mp4",
        "application/ogg": "video/ogg",
        "video/ogv": "video/ogg",
    }
    return aliases.get(mime, mime)


class SafeDownloader:
    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
        temp_dir: Path,
    ) -> None:
        self.settings = settings
        self._client = client
        self._owns_client = client is None
        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                follow_redirects=False,
                headers={"User-Agent": self.settings.app.user_agent},
            )
        return self._client

    async def aclose(self) -> None:
        # A phase can borrow one connection pool for successive batches.
        # Only the owner of the pool can release it.
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    # -- safety ----------------------------------------------------------
    async def validate_url(self, url: str) -> None:
        parts = urlsplit(url)
        scheme = (parts.scheme or "").lower()
        if scheme not in self.settings.download.allowed_schemes:
            raise UnsafeURLError(f"scheme {scheme!r} is not allowed", detail=url[:200])
        host = (parts.hostname or "").lower().rstrip(".")
        if not host:
            raise UnsafeURLError("URL has no host", detail=url[:200])
        if host in _BLOCKED_HOSTNAMES or host.endswith(".local") or host.endswith(".internal"):
            raise UnsafeURLError(f"host {host!r} is not allowed", detail=url[:200])

        try:
            addresses = [ipaddress.ip_address(host)]
        except ValueError:
            addresses = []

        if not addresses:
            try:
                loop = asyncio.get_running_loop()
                infos = await loop.run_in_executor(
                    None, socket.getaddrinfo, host, parts.port or (443 if scheme == "https" else 80)
                )
            except socket.gaierror as exc:
                raise DownloadError(f"DNS resolution failed for {host}", detail=str(exc)) from exc
            addresses = [ipaddress.ip_address(info[4][0]) for info in infos]

        if not self.settings.download.allow_private_networks:
            for address in addresses:
                if (
                    address.is_private
                    or address.is_loopback
                    or address.is_link_local
                    or address.is_reserved
                    or address.is_multicast
                    or address.is_unspecified
                ):
                    raise UnsafeURLError(
                        f"host {host!r} resolves to a non-public address ({address})",
                        detail=url[:200],
                    )

    async def resolve_final_url(self, url: str) -> str:
        """Follow redirects with per-hop validation and return the final URL.

        Used before handing a URL to FFmpeg's HTTP reader, so the URL FFmpeg
        sees has already passed the SSRF/private-network checks.
        """
        http = self.settings.http
        current = url
        attempt = 0
        for _hop in range(http.max_redirects + 1):
            await self.validate_url(current)
            while True:
                try:
                    async with self.client.stream(
                        "GET",
                        current,
                        timeout=httpx.Timeout(
                            http.total_timeout_s,
                            connect=http.connect_timeout_s,
                            read=http.read_timeout_s,
                        ),
                        headers={"Accept": "*/*", "Range": "bytes=0-1"},
                    ) as response:
                        if response.status_code in (429, 503) and attempt < http.retries:
                            delay = _retry_after_seconds(response.headers.get("retry-after")) or (
                                http.backoff_base_s ** (attempt + 1)
                            )
                            attempt += 1
                            await asyncio.sleep(min(delay, http.max_retry_after_s))
                            continue
                        if response.status_code in (301, 302, 303, 307, 308):
                            location = response.headers.get("location")
                            if not location:
                                raise DownloadError("redirect without Location header")
                            current = str(response.url.join(location))
                            break
                        if response.status_code >= 400:
                            raise DownloadError(
                                f"HTTP {response.status_code} while resolving URL",
                                detail=current[:200],
                            )
                        return str(response.url)
                except httpx.HTTPError as exc:
                    raise DownloadError("could not resolve media URL", detail=str(exc)) from exc
        raise DownloadError("too many redirects", detail=url[:200])

    # -- download --------------------------------------------------------
    async def download(
        self,
        url: str,
        *,
        media_type: MediaType,
        max_bytes: int | None = None,
        expected_mime: str | None = None,
    ) -> DownloadResult:
        http = self.settings.http
        limit = (
            max_bytes
            or (
                self.settings.limits.max_image_size_mb
                if media_type == MediaType.IMAGE
                else self.settings.limits.max_video_size_mb
            )
            * 1024
            * 1024
        )

        current_url = url
        attempt = 0
        for _hop in range(http.max_redirects + 1):
            await self.validate_url(current_url)
            while True:
                try:
                    async with self.client.stream(
                        "GET",
                        current_url,
                        timeout=httpx.Timeout(
                            http.total_timeout_s,
                            connect=http.connect_timeout_s,
                            read=http.read_timeout_s,
                        ),
                        headers={"Accept": "*/*"},
                    ) as response:
                        # Wikimedia's upload hosts rate-limit bursty concurrent
                        # downloads with 429; back off instead of losing the asset.
                        if response.status_code in (429, 503) and attempt < http.retries:
                            delay = _retry_after_seconds(response.headers.get("retry-after")) or (
                                http.backoff_base_s ** (attempt + 1)
                            )
                            attempt += 1
                            await asyncio.sleep(min(delay, http.max_retry_after_s))
                            continue
                        if response.status_code in (301, 302, 303, 307, 308):
                            location = response.headers.get("location")
                            if not location:
                                raise DownloadError(
                                    "redirect without Location header", detail=url[:200]
                                )
                            current_url = str(response.url.join(location))
                            break
                        if response.status_code >= 400:
                            raise DownloadError(
                                f"HTTP {response.status_code} while downloading",
                                detail=current_url[:200],
                            )
                        content_type = (
                            (response.headers.get("content-type") or "")
                            .split(";")[0]
                            .strip()
                            .lower()
                        )
                        declared_length = response.headers.get("content-length")
                        if (
                            declared_length
                            and declared_length.isdigit()
                            and int(declared_length) > limit
                        ):
                            raise DownloadError(
                                f"declared size {declared_length} exceeds limit {limit}",
                                detail=current_url[:200],
                            )
                        return await self._stream_to_file(
                            response,
                            url=current_url,
                            media_type=media_type,
                            limit=limit,
                            declared_mime=content_type,
                            expected_mime=expected_mime,
                        )
                except httpx.TimeoutException as exc:
                    raise DownloadError("download timed out", detail=current_url[:200]) from exc
                except httpx.HTTPError as exc:
                    raise DownloadError("download failed", detail=str(exc)) from exc

        raise DownloadError("too many redirects", detail=url[:200])

    async def _stream_to_file(
        self,
        response: httpx.Response,
        *,
        url: str,
        media_type: MediaType,
        limit: int,
        declared_mime: str,
        expected_mime: str | None,
    ) -> DownloadResult:
        digest = hashlib.sha256()
        total = 0
        head = b""
        # Provider-declared MIME types (e.g. Commons' "application/ogg") must be
        # compared in the same normalised form as the sniffe bytes.
        expected_mime = _normalize_mime(expected_mime) or None
        tmp_path = self.temp_dir / f".part-{hashlib.sha256(url.encode()).hexdigest()[:16]}"
        try:
            with tmp_path.open("wb") as handle:
                async for chunk in response.aiter_bytes(chunk_size=65536):
                    total += len(chunk)
                    if total > limit:
                        raise DownloadError(
                            f"download exceeded {limit // (1024 * 1024)} MB limit",
                            detail=url[:200],
                        )
                    if len(head) < 64:
                        head += chunk[: 64 - len(head)]
                    digest.update(chunk)
                    handle.write(chunk)
            if total == 0:
                raise DownloadError("downloaded file is empty", detail=url[:200])

            sniffed = sniff_mime(head)
            declared_mime = _normalize_mime(declared_mime)
            mime = sniffed or declared_mime or expected_mime
            if mime is None:
                raise DownloadError("could not determine media type", detail=url[:200])
            if sniffed and expected_mime and sniffed != expected_mime:
                raise DownloadError(
                    f"content is {sniffed} but provider declared {expected_mime}", detail=url[:200]
                )
            # A server claiming image/video while delivering other bytes is how
            # HTML or executable content would otherwise sneak through.
            if sniffed is None and declared_mime.startswith(("image/", "video/")):
                raise DownloadError(
                    "content bytes do not match the declared image/video type",
                    detail=url[:200],
                )
            if (
                sniffed
                and declared_mime.startswith(("image/", "video/"))
                and sniffed != declared_mime
            ):
                raise DownloadError(
                    f"declared {declared_mime} but content bytes are {sniffed}", detail=url[:200]
                )

            allowed = self.settings.download.allowed_mime_types.get(
                media_type.value
            ) or self.settings.download.allowed_mime_types.get("image", [])
            if allowed and mime not in allowed:
                raise DownloadError(f"mime type {mime} is not allowed", detail=url[:200])

            extension = extension_for_mime(mime) or EXTENSION_FALLBACK[media_type]
            final_path = self.temp_dir / f"{digest.hexdigest()[:24]}{extension}"
            tmp_path.replace(final_path)
            return DownloadResult(
                path=final_path,
                url=url,
                mime_type=mime,
                size_bytes=total,
                sha256=digest.hexdigest(),
            )
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
