"""Provider parsing tests using recorded-shape mocked responses."""

from __future__ import annotations

import httpx
import pytest
import respx

from core.config import ProviderConfig, load_config
from core.exceptions import ProviderRateLimited, UnsafeURLError
from core.schemas import DiscoveryMethod, LicenseStatus, MediaType
from media.downloader import SafeDownloader
from scrapers import build_providers
from scrapers.cleveland import ClevelandProvider
from scrapers.nasa import NasaProvider
from scrapers.openverse import OpenverseProvider
from scrapers.pexels import PexelsProvider
from scrapers.pixabay import PixabayProvider
from scrapers.smk import SmkProvider
from scrapers.wikimedia import WikimediaProvider

SETTINGS = load_config().settings


@pytest.fixture
def client():
    c = httpx.AsyncClient()
    yield c


WIKIMEDIA_PAYLOAD = {
    "query": {
        "pages": [
            {
                "pageid": 1,
                "ns": 6,
                "title": "File:Ambystoma mexicanum 1.jpg",
                "imageinfo": [
                    {
                        "user": "Stan Shebs",
                        "size": 214547,
                        "width": 1200,
                        "height": 1079,
                        "url": "https://upload.wikimedia.org/a.jpg",
                        "thumburl": "https://upload.wikimedia.org/a-thumb.jpg",
                        "descriptionurl": "https://commons.wikimedia.org/wiki/File:a.jpg",
                        "mime": "image/jpeg",
                        "extmetadata": {
                            "LicenseShortName": {"value": "CC BY 2.0"},
                            "LicenseUrl": {"value": "https://creativecommons.org/licenses/by/2.0/"},
                            "Artist": {"value": "<a href='#'>Stan Shebs</a>"},
                            "ImageDescription": {"value": "Photo of <i>Ambystoma</i> (axolotl)"},
                            "Categories": {"value": "Ambystoma mexicanum|Axolotls"},
                            "AttributionRequired": {"value": "true"},
                        },
                    }
                ],
            },
            {
                "pageid": 2,
                "ns": 6,
                "title": "File:GFDL only.jpg",
                "imageinfo": [
                    {
                        "url": "https://upload.wikimedia.org/b.jpg",
                        "mime": "image/jpeg",
                        "extmetadata": {"LicenseShortName": {"value": "GFDL"}},
                    }
                ],
            },
            {
                "pageid": 3,
                "ns": 6,
                "title": "File:Paper.pdf",
                "imageinfo": [
                    {
                        "url": "https://upload.wikimedia.org/c.pdf",
                        "mime": "application/pdf",
                        "extmetadata": {},
                    }
                ],
            },
        ]
    }
}

WIKIMEDIA_VIDEO_PAYLOAD = {
    "query": {
        "pages": [
            {
                "pageid": 9,
                "ns": 6,
                "title": "File:Apollo 11.ogv",
                "imageinfo": [
                    {
                        "user": "NASA",
                        "size": 42000000,
                        "width": 640,
                        "height": 480,
                        "duration": 74.6,
                        "url": "https://upload.wikimedia.org/apollo11.ogv",
                        "descriptionurl": "https://commons.wikimedia.org/wiki/File:Apollo_11.ogv",
                        "mime": "application/ogg",
                        "extmetadata": {
                            "LicenseShortName": {"value": "Public domain"},
                        },
                    }
                ],
            }
        ]
    }
}

OPENVERSE_PAYLOAD = {
    "results": [
        {
            "id": "abc",
            "title": "Axolotl",
            "url": "https://live.staticflickr.com/a.jpg",
            "thumbnail": "https://live.staticflickr.com/a-thumb.jpg",
            "creator": "Eike Roemer",
            "license": "by",
            "license_version": "2.0",
            "license_url": "https://creativecommons.org/licenses/by/2.0/",
            "foreign_landing_url": "https://www.flickr.com/photos/x/402470628",
            "width": 1024,
            "height": 768,
            "filetype": "jpg",
            "tags": [{"name": "axolotl"}, {"name": "aquarium"}],
        }
    ]
}

NASA_PAYLOAD = {
    "collection": {
        "items": [
            {
                "href": "https://images-assets.nasa.gov/image/PIA10217/collection.json",
                "data": [
                    {
                        "nasa_id": "PIA10217",
                        "title": "Saturn North Pole Hot Spot and Hexagon",
                        "description": "Saturn North Pole hexagon",
                        "media_type": "image",
                        "center": "JPL",
                        "keywords": ["Saturn", "Cassini"],
                    }
                ],
                "links": [
                    {
                        "href": "https://images-assets.nasa.gov/image/PIA10217/PIA10217~orig.jpg",
                        "rel": "canonical",
                        "width": 306,
                        "height": 293,
                    },
                    {
                        "href": "https://images-assets.nasa.gov/image/PIA10217/PIA10217~thumb.jpg",
                        "rel": "preview",
                    },
                ],
            },
            {
                "href": "https://images-assets.nasa.gov/video/x/collection.json",
                "data": [
                    {
                        "nasa_id": "x",
                        "title": "Mission video",
                        "media_type": "video",
                        "secondary_creator": "NASA",
                    }
                ],
                "links": [
                    {
                        "href": "https://images-assets.nasa.gov/video/x/x~small.mp4",
                        "render": "video",
                    }
                ],
            },
        ]
    }
}

PEXELS_PHOTOS = {
    "photos": [
        {
            "id": 42,
            "width": 4000,
            "height": 3000,
            "url": "https://www.pexels.com/photo/42/",
            "photographer": "Jane Doe",
            "alt": "axolotl",
            "src": {
                "original": "https://images.pexels.com/photos/42/original.jpg",
                "medium": "https://images.pexels.com/photos/42/medium.jpg",
            },
        }
    ]
}

PIXABAY_HITS = {
    "hits": [
        {
            "id": 7,
            "user": "PixUser",
            "tags": "axolotl, salamander",
            "largeImageURL": "https://cdn.pixabay.com/7_1280.jpg",
            "previewURL": "https://cdn.pixabay.com/7_640.jpg",
            "pageURL": "https://pixabay.com/photos/7/",
            "imageWidth": 1920,
            "imageHeight": 1280,
        }
    ]
}


async def test_wikimedia_parses_license_and_preview(client):
    cfg = ProviderConfig(base_url="https://commons.wikimedia.org/w/api.php")
    provider = WikimediaProvider(cfg, SETTINGS, client)
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://commons.wikimedia.org/w/api.php").mock(
            return_value=httpx.Response(200, json=WIKIMEDIA_PAYLOAD)
        )
        candidates = await provider.search("axolotl", limit=10)
    await client.aclose()

    assert len(candidates) == 2  # PDF is not a supported media type
    first = candidates[0]
    assert first.media_type == MediaType.IMAGE
    assert first.license_status == LicenseStatus.VERIFIED
    assert first.license_name == "CC BY 2.0"
    assert first.creator == "Stan Shebs"  # HTML stripped
    assert first.preview_url.endswith("a-thumb.jpg")
    assert first.license_info.requires_attribution is True
    assert candidates[1].license_status == LicenseStatus.INCOMPATIBLE


async def test_wikimedia_video_search_filters_filetype_and_maps_ogg(client):
    """Video queries must ask Commons for videos; .ogv must not be dropped."""
    cfg = ProviderConfig(base_url="https://commons.wikimedia.org/w/api.php")
    provider = WikimediaProvider(cfg, SETTINGS, client)
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get("https://commons.wikimedia.org/w/api.php").mock(
            return_value=httpx.Response(200, json=WIKIMEDIA_VIDEO_PAYLOAD)
        )
        candidates = await provider.search("apollo 11", limit=5, media_type=MediaType.VIDEO)
    await client.aclose()

    searched = route.calls[0].request.url.params["gsrsearch"]
    assert "filetype:video" in searched
    assert len(candidates) == 1
    assert candidates[0].media_type == MediaType.VIDEO
    assert candidates[0].mime_type == "video/ogg"
    assert candidates[0].duration == pytest.approx(74.6)


async def test_openverse_maps_license(client):
    cfg = ProviderConfig(base_url="https://api.openverse.org/v1")
    provider = OpenverseProvider(cfg, SETTINGS, client)
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://api.openverse.org/v1/images/").mock(
            return_value=httpx.Response(200, json=OPENVERSE_PAYLOAD)
        )
        candidates = await provider.search("axolotl", limit=5)
    await client.aclose()
    assert len(candidates) == 1
    assert candidates[0].license_name == "CC BY 2.0"
    assert candidates[0].license_status == LicenseStatus.VERIFIED
    assert candidates[0].tags == ["axolotl", "aquarium"]
    assert candidates[0].mime_type == "image/jpeg"


async def test_openverse_declares_no_video_support(client):
    """Openverse has no /v1/videos/ endpoint, so video requests are a no-op."""
    cfg = ProviderConfig(base_url="https://api.openverse.org/v1")
    provider = OpenverseProvider(cfg, SETTINGS, client)
    assert provider.supported_media_types == (MediaType.IMAGE,)
    with respx.mock(assert_all_called=False) as mock:
        route = mock.get("https://api.openverse.org/v1/videos/").mock(
            return_value=httpx.Response(404)
        )
        candidates = await provider.search("axolotl", limit=5, media_type=MediaType.VIDEO)
    await client.aclose()
    assert candidates == []
    assert route.call_count == 0


async def test_nasa_image_accepted_video_unverified(client):
    cfg = ProviderConfig(base_url="https://images-api.nasa.gov")
    provider = NasaProvider(cfg, SETTINGS, client)
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://images-api.nasa.gov/search").mock(
            return_value=httpx.Response(200, json=NASA_PAYLOAD)
        )
        candidates = await provider.search("saturn", limit=5)
    await client.aclose()
    assert len(candidates) == 2
    image = next(c for c in candidates if c.media_type == MediaType.IMAGE)
    video = next(c for c in candidates if c.media_type == MediaType.VIDEO)
    assert image.license_status == LicenseStatus.VERIFIED
    assert image.media_url.endswith("~orig.jpg")
    # NASA video reuse is not established by metadata -> rejected conservatively.
    assert video.license_status == LicenseStatus.UNVERIFIED


async def test_nasa_third_party_marker_unverified(client):
    payload = {
        "collection": {
            "items": [
                {
                    "href": "x",
                    "data": [
                        {
                            "nasa_id": "img",
                            "title": "Composite image",
                            "description": "Credit: ESA and University of Arizona",
                            "media_type": "image",
                        }
                    ],
                    "links": [
                        {
                            "href": "https://images-assets.nasa.gov/image/img/~orig.jpg",
                            "rel": "canonical",
                        }
                    ],
                }
            ]
        }
    }
    cfg = ProviderConfig(base_url="https://images-api.nasa.gov")
    provider = NasaProvider(cfg, SETTINGS, client)
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://images-api.nasa.gov/search").mock(
            return_value=httpx.Response(200, json=payload)
        )
        candidates = await provider.search("composite", limit=5)
    await client.aclose()
    assert candidates[0].license_status == LicenseStatus.UNVERIFIED


async def test_pexels_missing_key_returns_empty(monkeypatch, client):
    monkeypatch.delenv("PEXELS_API_KEY", raising=False)
    cfg = ProviderConfig(
        base_url="https://api.pexels.com", requires_key=True, key_env="PEXELS_API_KEY"
    )
    provider = PexelsProvider(cfg, SETTINGS, client)
    assert await provider.search("axolotl", limit=5) == []
    await client.aclose()


async def test_pexels_parses_photo_with_key(monkeypatch, client):
    monkeypatch.setenv("PEXELS_API_KEY", "key")
    cfg = ProviderConfig(
        base_url="https://api.pexels.com", requires_key=True, key_env="PEXELS_API_KEY"
    )
    provider = PexelsProvider(cfg, SETTINGS, client)
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://api.pexels.com/v1/search").mock(
            return_value=httpx.Response(200, json=PEXELS_PHOTOS)
        )
        mock.get("https://api.pexels.com/videos/search").mock(
            return_value=httpx.Response(200, json={"videos": []})
        )
        candidates = await provider.search("axolotl", limit=5)
    await client.aclose()
    assert len(candidates) == 1
    assert candidates[0].license_name == "Pexels License"
    assert candidates[0].license_status == LicenseStatus.VERIFIED
    assert candidates[0].license_info.requires_attribution is False


async def test_pixabay_missing_key_returns_empty(monkeypatch, client):
    monkeypatch.delenv("PIXABAY_API_KEY", raising=False)
    cfg = ProviderConfig(
        base_url="https://pixabay.com/api", requires_key=True, key_env="PIXABAY_API_KEY"
    )
    provider = PixabayProvider(cfg, SETTINGS, client)
    assert await provider.search("axolotl", limit=5) == []
    await client.aclose()


async def test_pixabay_parses_photo(monkeypatch, client):
    monkeypatch.setenv("PIXABAY_API_KEY", "key")
    cfg = ProviderConfig(
        base_url="https://pixabay.com/api", requires_key=True, key_env="PIXABAY_API_KEY"
    )
    provider = PixabayProvider(cfg, SETTINGS, client)
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://pixabay.com/api/").mock(
            return_value=httpx.Response(200, json=PIXABAY_HITS)
        )
        mock.get("https://pixabay.com/api/videos/").mock(
            return_value=httpx.Response(200, json={"hits": []})
        )
        candidates = await provider.search("axolotl", limit=5)
    await client.aclose()
    assert len(candidates) == 1
    assert candidates[0].width == 1920
    assert candidates[0].license_status == LicenseStatus.VERIFIED


SMK_PAYLOAD = {
    "found": 2,
    "items": [
        {
            "id": "1170023372_object",
            "object_number": "KKSgb12522",
            "public_domain": True,
            "titles": [{"title": "Horsens", "type": "beskrivelse", "language": "dansk"}],
            "image_thumbnail": "https://iip-thumb.smk.dk/iiif/jp2/x.jpg/full/!1024,/0/default.jpg",
            "image_native": "https://api.smk.dk/api/v1/download/abc/KKSgb12522.jpg",
            "image_width": 1024,
            "image_height": 800,
            "image_mime_type": "image/jpeg",
            "production_date": [{"period": "1823"}],
            "production": [{"creator": "Lange, Søren L."}],
            "object_names": [{"name": "Maleri"}],
            "content_subject": [{"name": "heste"}],
            "frontend_url": "https://open.smk.dk/artwork/image/KKSgb12522",
        },
        {
            "id": "x",
            "public_domain": False,
            "image_thumbnail": "https://iip-thumb.smk.dk/iiif/jp2/y.jpg",
        },
    ],
}

CLEVELAND_PAYLOAD = {
    "data": [
        {
            "id": 123,
            "title": "Axolotl study",
            "creation_date": "1880",
            "share_license_status": "CC0",
            "type": "Drawing",
            "url": "https://clevelandart.org/art/123",
            "creators": [{"description": "An Artist"}],
            "images": {
                "web": {
                    "url": "https://openaccess-cdn.clevelandart.org/123.jpg",
                    "width": 1200,
                    "height": 900,
                },
                "print": {"url": "https://openaccess-cdn.clevelandart.org/123_print.jpg"},
            },
        },
        {
            "id": 124,
            "title": "All rights reserved work",
            "share_license_status": "Copyrighted",
            "images": {"web": {"url": "https://openaccess-cdn.clevelandart.org/124.jpg"}},
        },
    ]
}


async def test_smk_accepts_only_public_domain(client):
    cfg = ProviderConfig(base_url="https://api.smk.dk/api/v1/art/search/")
    provider = SmkProvider(cfg, SETTINGS, client)
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://api.smk.dk/api/v1/art/search/").mock(
            return_value=httpx.Response(200, json=SMK_PAYLOAD)
        )
        candidates = await provider.search("horses", limit=5)
    await client.aclose()
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.license_status == LicenseStatus.VERIFIED
    assert candidate.discovery_method == DiscoveryMethod.MEDIA_API
    assert candidate.creator == "Lange, Søren L."
    assert candidate.date == "1823"
    assert candidate.media_url.startswith("https://iip-thumb.smk.dk/")


async def test_cleveland_accepts_only_cc0(client):
    cfg = ProviderConfig(base_url="https://openaccess-api.clevelandart.org/api")
    provider = ClevelandProvider(cfg, SETTINGS, client)
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://openaccess-api.clevelandart.org/api/artworks/").mock(
            return_value=httpx.Response(200, json=CLEVELAND_PAYLOAD)
        )
        candidates = await provider.search("axolotl", limit=5)
    await client.aclose()
    assert len(candidates) == 1
    assert candidates[0].license_status == LicenseStatus.VERIFIED
    assert candidates[0].creator == "An Artist"
    assert candidates[0].width == 1200


async def test_site_providers_build_with_query_cap(client):
    config = load_config()
    providers = build_providers(config.settings, client, config)
    assert "web:internet_archive" in providers
    assert providers["web:internet_archive"].max_queries == 4
    assert "cleveland" in providers and "smk" in providers


async def test_rate_limit_raises_after_retries(client):
    cfg = ProviderConfig(base_url="https://example.org/api", min_interval_s=0)
    provider = OpenverseProvider(cfg, load_config().settings, client)
    with respx.mock(assert_all_called=False) as mock:
        mock.get(url__startswith="https://example.org/api/images/").mock(
            return_value=httpx.Response(429, headers={"retry-after": "0"})
        )
        with pytest.raises(ProviderRateLimited):
            await provider.search("x", limit=1)
    await client.aclose()


async def test_long_cooldown_preserves_budget_for_other_providers(client):
    cfg = ProviderConfig(base_url="https://example.org/api", min_interval_s=0)
    provider = OpenverseProvider(cfg, load_config().settings, client)
    with respx.mock() as mock:
        route = mock.get(url__startswith="https://example.org/api/images/").mock(
            return_value=httpx.Response(429, headers={"retry-after": "120"})
        )
        for query in ("river", "rapids"):
            with pytest.raises(ProviderRateLimited):
                await provider.search(query, limit=1)
        assert route.call_count == 1
    await client.aclose()


async def test_same_clip_falls_back_only_on_oversized_header(client, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.exceptions import DownloadError
    from core.pipeline import Phase1Pipeline, PipelineOptions

    cfg = load_config()
    provider = PexelsProvider(cfg.providers.providers["pexels"], cfg.settings, client)
    files = [
        dict(width=w, height=h, file_type="video/mp4", link=f"https://example.org/{h}.mp4")
        for w, h in [(1920, 1080), (1280, 720), (640, 360)]
    ]
    item = provider._parse_video(
        dict(id=5, user={"name": "Artist"}, video_files=files, url="https://pexels.com/video/5"),
        "bird",
    )
    assert item.media_url.endswith("1080.mp4") and "smaller_mp4" not in item.model_dump()
    pipe = Phase1Pipeline(cfg, PipelineOptions(topic="bird", offline=True, run_id="fixture"))
    monkeypatch.setattr(
        "core.pipeline.validate_video",
        lambda *args: SimpleNamespace(width=1280, height=720, duration=4),
    )
    result = SimpleNamespace(
        path=tmp_path / "bird.mp4", sha256="a" * 64, size_bytes=34, mime_type="video/mp4"
    )
    pipe._downloader = SimpleNamespace(
        download=AsyncMock(
            side_effect=[DownloadError("declared size 90000000 exceeds limit"), result]
        )
    )
    await pipe._download_one(item)
    assert item.media_url.endswith("720.mp4") and item.height == 720
    assert item.creator == "Artist" and item.content_sha256 == result.sha256
    assert (
        len({call.kwargs["max_bytes"] for call in pipe._downloader.download.await_args_list}) == 1
    )
    await client.aclose()


async def test_downloader_rejects_unsafe_schemes(tmp_path):
    downloader = SafeDownloader(SETTINGS, temp_dir=tmp_path)
    for url in (
        "file:///etc/passwd",
        "ftp://example.org/a.jpg",
        "http://127.0.0.1/a.jpg",
        "http://169.254.169.254/latest/meta-data/",
        "http://localhost/a.jpg",
    ):
        with pytest.raises(UnsafeURLError):
            await downloader.validate_url(url)
    await downloader.aclose()


async def test_downloader_accepts_public_ip(tmp_path):
    downloader = SafeDownloader(SETTINGS, temp_dir=tmp_path)
    await downloader.validate_url("https://93.184.216.34/a.jpg")
    await downloader.aclose()
