"""Media handling: licensing, downloading, validation, dedupe, frames."""

from __future__ import annotations

from media.licensing import LicenseDecision, build_attribution, classify_license

__all__ = ["LicenseDecision", "build_attribution", "classify_license"]
