"""HTML media extraction tests (Scrapy-free, parser level)."""

from __future__ import annotations

import json

from scrapers.web_scraper import detect_page_license, extract_media_refs

HTML = """
<!doctype html>
<html><head>
  <title>Axolotl gallery</title>
  <meta property="og:image" content="/img/og.jpg" />
  <meta property="og:video" content="https://cdn.example.org/clip.mp4" />
  <link rel="image_src" href="/img/link.jpg" />
  <meta name="license" content="https://creativecommons.org/publicdomain/zero/1.0/" />
  <script type="application/ld+json">
  {"@context":"https://schema.org","@type":"ImageObject","contentUrl":"/img/jsonld.jpg"}
  </script>
</head>
<body>
  <img src="/img/a.jpg" alt="axolotl" width="1200" height="800" />
  <img src="/img/pixel.gif" width="1" height="1" />
  <img data-src="/img/lazy.jpg" src="data:image/gif;base64,R0lGOD" alt="lazy" />
  <img srcset="/img/small.jpg 400w, /img/large.jpg 1600w" />
  <picture><source srcset="/img/pic.webp 800w" type="image/webp" /></picture>
  <video src="/media/v.mp4" poster="/img/poster.jpg"></video>
  <a href="/downloads/file.webm">download</a>
  <a href="/about">about</a>
</body></html>
"""


def test_extracts_all_media_sources():
    refs = extract_media_refs(HTML, "https://example.org/page")
    urls = {r.url for r in refs}
    assert "https://example.org/img/a.jpg" in urls
    assert "https://example.org/img/lazy.jpg" in urls
    assert "https://example.org/img/large.jpg" in urls  # highest srcset candidate
    assert "https://example.org/img/pic.webp" in urls
    assert "https://example.org/img/og.jpg" in urls
    assert "https://example.org/img/link.jpg" in urls
    assert "https://example.org/img/jsonld.jpg" in urls
    assert "https://example.org/media/v.mp4" in urls
    assert "https://example.org/img/poster.jpg" in urls
    assert "https://cdn.example.org/clip.mp4" in urls
    assert "https://example.org/downloads/file.webm" in urls


def test_tracking_pixels_and_non_media_links_skipped():
    urls = {r.url for r in extract_media_refs(HTML, "https://example.org/page")}
    assert not any("pixel" in url for url in urls)
    assert not any(url.endswith("/about") for url in urls)


def test_video_can_be_disabled():
    refs = extract_media_refs(HTML, "https://example.org/", allow_video=False)
    assert all(r.kind.value == "image" for r in refs)


def test_domain_filter_applied():
    html = HTML + '<img src="https://tracker.other.net/bad.jpg" />'
    refs = extract_media_refs(html, "https://example.org/page", allowed_domains=["example.org"])
    assert all("other.net" not in r.url for r in refs)
    # Subdomains of an approved domain remain allowed.
    assert any("example.org" in r.url for r in refs)


def test_relative_and_protocol_relative_urls_are_absolute():
    refs = extract_media_refs(
        '<img src="//cdn.example.org/x.jpg"><img src="rel/y.jpg">', "https://example.org/a/b"
    )
    urls = {r.url for r in refs}
    assert "https://cdn.example.org/x.jpg" in urls
    assert "https://example.org/a/rel/y.jpg" in urls


def test_license_detected_from_license_link():
    html = '<a rel="license" href="https://creativecommons.org/publicdomain/zero/1.0/">CC0</a>'
    name, url = detect_page_license(html)
    assert name == "CC0"
    assert url.endswith("zero/1.0/")


def test_license_detected_from_meta():
    html = '<meta name="license" content="https://creativecommons.org/licenses/by/4.0/">'
    name, url = detect_page_license(html)
    assert name is None
    assert url.endswith("by/4.0/")


def test_missing_license_returns_none():
    assert detect_page_license("<p>all rights reserved</p>") == (None, None)


def test_jsonld_nested_objects_are_walked():
    payload = {
        "@type": "Article",
        "image": {"@type": "ImageObject", "contentUrl": "https://example.org/z.jpg"},
        "video": [
            {"@type": "VideoObject", "contentUrl": "https://example.org/z.mp4"},
        ],
    }
    html = f'<script type="application/ld+json">{json.dumps(payload)}</script>'
    refs = extract_media_refs(html, "https://example.org/")
    urls = {r.url: r.kind.value for r in refs}
    assert urls.get("https://example.org/z.jpg") == "image"
    assert urls.get("https://example.org/z.mp4") == "video"
