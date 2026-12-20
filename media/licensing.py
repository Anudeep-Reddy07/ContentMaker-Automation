"""License verification: a mandatory eligibility gate, not a score.

Policy (conservative by design):

* ACCEPTED families: public domain, CC0, CC BY (any version), and the
  provider-specific commercial licenses of Pexels and Pixabay.
* REJECTED families: non-commercial, no-derivatives, share-alike (obligations
  are unresolved for this use case), all-rights-reserved, editorial-only.
* UNKNOWN: everything else, including missing metadata. Unknown is never
  accepted.

Nothing here assumes a whole provider is safe: the caller must pass the
per-asset license metadata reported by the provider.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.schemas import LicenseStatus

_CC_HOST = "creativecommons.org"

_PD_MARKERS = (
    "public domain",
    "publicdomain",
    "pdm",
    "no known copyright",
    "no copyright",
    "us government work",
    "nasa public domain",
    "pd-us",
    "pd-old",
    "cc-publicdomain",
)
_CC0_MARKERS = ("cc0", "cc-0", "cc zero", "publicdomain/zero")
_SA_MARKERS = (
    "by-sa",
    "by_sa",
    "share-alike",
    "sharealike",
    "sa 4.0",
    "sa 3.0",
    "gfdl",
    "gnu.org/licenses/fdl",
    "fal 1.3",
)
_NC_MARKERS = ("by-nc", "by_nc", "noncommercial", "non-commercial", "nc 4.0", "nc 3.0")
_ND_MARKERS = ("by-nd", "by_nd", "noderiv", "no-derivatives", "no derivatives", "nd 4.0")
_RESTRICTED_MARKERS = (
    "all rights reserved",
    "copyright",
    "editorial",
    "rights managed",
    "getty",
    "afp",
    "reuters",
    "ap images",
)


@dataclass(frozen=True)
class LicenseDecision:
    allowed: bool
    status: LicenseStatus
    family: str
    requires_attribution: bool
    reason: str
    license_name: str | None = None
    license_url: str | None = None


def _normalize(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value.strip().lower())


def classify_license(
    license_name: str | None,
    license_url: str | None,
    *,
    extra_terms: str | None = None,
) -> LicenseDecision:
    """Classify a single asset's license metadata into an eligibility decision."""
    name = _normalize(license_name)
    url = _normalize(license_url)
    extra = _normalize(extra_terms)
    haystack = " ".join(filter(None, (name, url, extra)))

    if not haystack:
        return LicenseDecision(
            allowed=False,
            status=LicenseStatus.UNVERIFIED,
            family="unknown",
            requires_attribution=True,
            reason="no license metadata reported by the provider",
            license_name=license_name,
            license_url=license_url,
        )

    # Specific restrictions are checked first: "CC BY-SA" also contains "by".
    if any(marker in haystack for marker in _NC_MARKERS):
        return _reject(license_name, license_url, "non_commercial", "non-commercial restriction")
    if any(marker in haystack for marker in _ND_MARKERS):
        return _reject(license_name, license_url, "no_derivatives", "no-derivatives restriction")
    if any(marker in haystack for marker in _SA_MARKERS):
        return _reject(
            license_name,
            license_url,
            "share_alike",
            "share-alike obligations are unresolved for video reuse",
        )

    # Provider-specific blanket licenses that permit commercial reuse.
    for provider_name, family, url_fragment in (
        ("unsplash license", "unsplash_license", "unsplash.com/license"),
        ("pexels license", "pexels_license", "pexels.com/license"),
        ("pixabay license", "pixabay_license", "pixabay.com/service/license"),
        ("pixabay content license", "pixabay_license", "pixabay.com/service/license"),
        # Pixnio's site license states the images are free for personal and
        # commercial use, in the public domain. It is the site's own licence
        # page (declared per item), not a Creative Commons deed.
        ("pixnio license", "pixnio_license", "pixnio.com/license"),
    ):
        if provider_name in haystack or (url_fragment and url_fragment in url):
            return LicenseDecision(
                allowed=True,
                status=LicenseStatus.VERIFIED,
                family=family,
                requires_attribution=False,
                reason="provider-specific commercial-use license",
                license_name=license_name or provider_name.title(),
                license_url=license_url,
            )

    if any(marker in haystack for marker in _CC0_MARKERS):
        return LicenseDecision(
            allowed=True,
            status=LicenseStatus.VERIFIED,
            family="cc0",
            requires_attribution=False,
            reason="CC0 public-domain dedication",
            license_name=license_name or "CC0 1.0",
            license_url=license_url,
        )

    if any(marker in haystack for marker in _PD_MARKERS):
        return LicenseDecision(
            allowed=True,
            status=LicenseStatus.VERIFIED,
            family="public_domain",
            requires_attribution=False,
            reason="public domain",
            license_name=license_name or "Public domain",
            license_url=license_url,
        )

    # CC BY: requires a positive attribution marker, and the URL must not point
    # at a restricted deed (already handled above).
    cc_by = (
        "cc by" in haystack
        or "cc-by" in haystack
        or f"{_CC_HOST}/licenses/by/" in haystack
        or f"{_CC_HOST}/licenses/by/" in url
        or ("attribution" in haystack and "creativecommons" in haystack)
    )
    if cc_by:
        return LicenseDecision(
            allowed=True,
            status=LicenseStatus.VERIFIED,
            family="cc_by",
            requires_attribution=True,
            reason="CC BY permits commercial reuse with attribution",
            license_name=license_name or "CC BY",
            license_url=license_url,
        )

    if any(marker in haystack for marker in _RESTRICTED_MARKERS):
        return _reject(
            license_name, license_url, "restricted", "all-rights-reserved or editorial-only terms"
        )

    return LicenseDecision(
        allowed=False,
        status=LicenseStatus.UNVERIFIED,
        family="unknown",
        requires_attribution=True,
        reason=f"unrecognised license terms: {license_name or license_url!r}",
        license_name=license_name,
        license_url=license_url,
    )


def _reject(
    license_name: str | None, license_url: str | None, family: str, reason: str
) -> LicenseDecision:
    return LicenseDecision(
        allowed=False,
        status=LicenseStatus.INCOMPATIBLE,
        family=family,
        requires_attribution=True,
        reason=reason,
        license_name=license_name,
        license_url=license_url,
    )


def build_attribution(
    *,
    creator: str | None,
    license_name: str | None,
    license_url: str | None,
    source_page_url: str | None,
    provider: str,
    title: str | None = None,
) -> str:
    """Attribution text preserved for later publishing phases."""
    parts: list[str] = []
    if title:
        parts.append(f'"{title}"')
    if creator:
        parts.append(f"by {creator}")
    via = source_page_url or provider
    parts.append(f"via {provider} ({via})")
    if license_name:
        parts.append(f"licensed under {license_name}")
    if license_url:
        parts.append(license_url)
    return ", ".join(parts)


def normalize_license_for_display(license_name: str | None) -> str | None:
    if not license_name:
        return None
    cleaned = re.sub(r"\s+", " ", license_name).strip()
    return cleaned or None
