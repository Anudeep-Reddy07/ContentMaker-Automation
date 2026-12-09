"""License gate tests: conservative by design."""

from __future__ import annotations

import pytest

from core.schemas import LicenseStatus
from media.licensing import build_attribution, classify_license


@pytest.mark.parametrize(
    ("name", "url"),
    [
        ("CC0", "https://creativecommons.org/publicdomain/zero/1.0/"),
        ("CC0 1.0", None),
        ("Public domain", None),
        ("PD-US", "https://creativecommons.org/publicdomain/mark/1.0/"),
        ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),
        ("CC BY-SA 2.0 DE", None),
        ("Pexels License", "https://www.pexels.com/license/"),
        ("Pixabay Content License", "https://pixabay.com/service/license-summary/"),
    ],
)
def test_accepted_license_families(name, url):
    # CC BY-SA is listed here only to assert it is *not* silently accepted below.
    decision = classify_license(name, url)
    if "SA" in (name or "").upper():
        assert decision.allowed is False
        assert decision.family == "share_alike"
        return
    assert decision.allowed is True
    assert decision.status == LicenseStatus.VERIFIED


@pytest.mark.parametrize(
    ("name", "url", "family"),
    [
        ("CC BY-NC 4.0", "https://creativecommons.org/licenses/by-nc/4.0/", "non_commercial"),
        ("CC BY-ND 4.0", "https://creativecommons.org/licenses/by-nd/4.0/", "no_derivatives"),
        ("CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/", "share_alike"),
        ("GFDL", "https://www.gnu.org/licenses/fdl-1.3.html", "share_alike"),
        ("All rights reserved", None, "restricted"),
        ("Editorial use only", None, "restricted"),
    ],
)
def test_rejected_license_families(name, url, family):
    decision = classify_license(name, url)
    assert decision.allowed is False
    assert decision.status == LicenseStatus.INCOMPATIBLE
    assert decision.family == family


def test_missing_metadata_is_unverified_not_accepted():
    decision = classify_license(None, None)
    assert decision.allowed is False
    assert decision.status == LicenseStatus.UNVERIFIED
    assert decision.family == "unknown"


def test_unrecognised_license_is_unverified():
    decision = classify_license("Some custom museum terms", "https://example.org/terms")
    assert decision.allowed is False
    assert decision.status == LicenseStatus.UNVERIFIED


def test_cc_by_requires_attribution():
    decision = classify_license("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")
    assert decision.requires_attribution is True


def test_cc0_does_not_require_attribution():
    decision = classify_license("CC0", None)
    assert decision.requires_attribution is False


def test_build_attribution_includes_creator_and_license():
    text = build_attribution(
        creator="Stan Shebs",
        license_name="CC BY 2.0",
        license_url="https://creativecommons.org/licenses/by/2.0/",
        source_page_url="https://commons.wikimedia.org/wiki/File:x.jpg",
        provider="wikimedia",
        title="Ambystoma mexicanum",
    )
    assert "Stan Shebs" in text
    assert "CC BY 2.0" in text
    assert "wikimedia" in text
