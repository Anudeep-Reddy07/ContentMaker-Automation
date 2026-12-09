"""Bounded downloader tests (network mocked)."""

from __future__ import annotations

import io

import httpx
import pytest
import respx
from PIL import Image

from core.exceptions import DownloadError, UnsafeURLError
from core.schemas import MediaType
from media.downloader import SafeDownloader


def png_bytes(size: tuple[int, int] = (10, 10)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (0, 120, 200)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def downloader(config, tmp_path):
    client = httpx.AsyncClient(follow_redirects=False)
    instance = SafeDownloader(config.settings, client=client, temp_dir=tmp_path / "dl")
    yield instance


async def test_size_limit_enforced(downloader):
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://93.184.216.34/big.png").mock(
            return_value=httpx.Response(
                200,
                content=b"\x89PNG\r\n\x1a\n" + b"0" * 5000,
                headers={"content-type": "image/png"},
            )
        )
        with pytest.raises(DownloadError, match="exceed"):
            await downloader.download(
                "https://93.184.216.34/big.png", media_type=MediaType.IMAGE, max_bytes=1000
            )
    await downloader.aclose()


async def test_declared_length_over_limit_rejected(downloader):
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://93.184.216.34/huge.jpg").mock(
            return_value=httpx.Response(
                200,
                content=png_bytes(),
                headers={"content-type": "image/jpeg", "content-length": "99999999"},
            )
        )
        with pytest.raises(DownloadError, match="exceeds limit"):
            await downloader.download(
                "https://93.184.216.34/huge.jpg", media_type=MediaType.IMAGE, max_bytes=1024
            )
    await downloader.aclose()


async def test_html_masquerading_as_image_rejected(downloader):
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://93.184.216.34/fake.png").mock(
            return_value=httpx.Response(
                200,
                content=b"<html><script>alert(1)</script></html>",
                headers={"content-type": "image/png"},
            )
        )
        with pytest.raises(DownloadError, match="do not match"):
            await downloader.download("https://93.184.216.34/fake.png", media_type=MediaType.IMAGE)
    await downloader.aclose()


async def test_mime_mismatch_rejected(downloader):
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://93.184.216.34/x.png").mock(
            return_value=httpx.Response(
                200, content=png_bytes(), headers={"content-type": "image/jpeg"}
            )
        )
        with pytest.raises(DownloadError, match="declared"):
            await downloader.download("https://93.184.216.34/x.png", media_type=MediaType.IMAGE)
    await downloader.aclose()


async def test_successful_download_hashes_and_safe_name(downloader):
    content = png_bytes()
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://93.184.216.34/ok.png").mock(
            return_value=httpx.Response(200, content=content, headers={"content-type": "image/png"})
        )
        result = await downloader.download(
            "https://93.184.216.34/ok.png", media_type=MediaType.IMAGE
        )
    await downloader.aclose()
    assert result.mime_type == "image/png"
    assert result.path.exists()
    assert result.path.name.endswith(".png")
    assert len(result.path.name) <= 40
    assert result.size_bytes == len(content)


async def test_redirect_to_private_address_is_blocked(downloader):
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://93.184.216.34/redir.jpg").mock(
            return_value=httpx.Response(302, headers={"location": "http://127.0.0.1/secret.jpg"})
        )
        with pytest.raises(UnsafeURLError):
            await downloader.download("https://93.184.216.34/redir.jpg", media_type=MediaType.IMAGE)
    await downloader.aclose()


async def test_http_error_surfaces_as_download_error(downloader):
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://93.184.216.34/missing.jpg").mock(return_value=httpx.Response(404))
        with pytest.raises(DownloadError, match="HTTP 404"):
            await downloader.download(
                "https://93.184.216.34/missing.jpg", media_type=MediaType.IMAGE
            )
    await downloader.aclose()


async def test_empty_body_rejected(downloader):
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://93.184.216.34/empty.jpg").mock(
            return_value=httpx.Response(200, content=b"", headers={"content-type": "image/jpeg"})
        )
        with pytest.raises(DownloadError, match="empty"):
            await downloader.download("https://93.184.216.34/empty.jpg", media_type=MediaType.IMAGE)
    await downloader.aclose()


async def test_rate_limited_download_is_retried(config, tmp_path):
    """Wikimedia upload hosts answer 429 on bursty video downloads."""
    config.settings.http.retries = 1
    config.settings.http.backoff_base_s = 0.0
    client = httpx.AsyncClient(follow_redirects=False)
    downloader = SafeDownloader(config.settings, client=client, temp_dir=tmp_path / "dl")
    url = "https://93.184.216.34/clip.png"
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get(url).mock(
            side_effect=[
                httpx.Response(429, headers={"retry-after": "0"}),
                httpx.Response(200, content=png_bytes(), headers={"content-type": "image/png"}),
            ]
        )
        result = await downloader.download(url, media_type=MediaType.IMAGE)
    await downloader.aclose()
    assert route.call_count == 2
    assert result.mime_type == "image/png"


async def test_ogg_video_is_normalised_and_extension_matches(downloader):
    url = "https://93.184.216.34/clip.ogv"
    with respx.mock(assert_all_called=False) as mock:
        mock.get(url).mock(
            return_value=httpx.Response(
                200,
                content=b"OggS" + b"\x00" * 200,
                headers={"content-type": "application/ogg"},
            )
        )
        result = await downloader.download(
            url, media_type=MediaType.VIDEO, expected_mime="application/ogg"
        )
    await downloader.aclose()
    assert result.mime_type == "video/ogg"
    assert result.path.suffix == ".ogv"
