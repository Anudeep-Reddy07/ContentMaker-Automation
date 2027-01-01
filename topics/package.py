"""Backward-compatible Phase 2 handoff validation; no media or evidence fabrication."""

import re
from pathlib import PurePosixPath
from urllib.parse import urlsplit

from core.review import POLICY
from core.schemas import MediaCandidate
from topics.assets import distinct_accepted
from topics.evidence import explicit_causal_support, explicit_population, missing_evidence
from topics.models import Claim, Source, Topic


class PackageError(ValueError):
    pass


def web_url(value):
    parts = urlsplit(value or "")
    return parts.scheme in {"http", "https"} and bool(parts.hostname) and not parts.username


def relative_path(value):
    path = PurePosixPath(value)
    return bool(value) and not path.is_absolute() and ".." not in path.parts and "\\" not in value


def validate_package(package):
    errors = []
    if package.get("schema_version") not in {1, 2}:
        errors.append("unsupported schema_version")
    try:
        topic = Topic.model_validate(package.get("topic", {}))
        if not topic.topic_id or not topic.primary_subject.strip():
            errors.append("missing topic identity or resolved subject")
    except ValueError as exc:
        errors.append("invalid topic: " + str(exc))
    angle = package.get("narrative_angle")
    if not isinstance(angle, str) or not angle.strip():
        errors.append("missing narrative_angle")
    sources = {}
    for s in package.get("sources", []):
        try:
            source = Source.model_validate(dict(s, text=s.get("text", "")))
            sources[source.url] = source
        except ValueError:
            errors.append("invalid source metadata")
    claims = []
    for c in package.get("verified_claims", []):
        try:
            claim = Claim.model_validate(c)
            if claim.verification_status != "Supported" or not claim.supporting:
                errors.append("claim is not approved with evidence: " + claim.claim_id)
            if missing_evidence(claim.text):
                errors.append("missing factual evidence: " + claim.claim_id)
            if not explicit_population(claim.text, claim.supporting):
                errors.append("unsupported population in claim: " + claim.claim_id)
            if not explicit_causal_support(claim):
                errors.append("unsupported causal explanation in claim: " + claim.claim_id)
            for citation in claim.supporting:
                if not web_url(citation.url) or citation.url not in sources:
                    errors.append("missing retrieved source: " + citation.url)
                elif (
                    sources[citation.url].text
                    and citation.excerpt not in sources[citation.url].text
                ):
                    errors.append("excerpt absent from retrieved document")
            claims.append(claim)
        except ValueError:
            errors.append("invalid approved claim")
    claim_ids = {c.claim_id for c in claims}
    if not claims or len(claim_ids) != len(claims):
        errors.append("missing or duplicate approved claims")
    assets = []
    ids = set()
    for raw in package.get("accepted_media", []):
        try:
            allowed = {k: v for k, v in raw.items() if k in MediaCandidate.model_fields}
            asset = MediaCandidate.model_validate(allowed)
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", asset.candidate_id):
                errors.append("unsafe media identity")
            if asset.candidate_id in ids:
                errors.append("duplicate media ID")
            ids.add(asset.candidate_id)
            if not re.fullmatch(r"[0-9a-f]{64}", asset.content_sha256 or ""):
                errors.append("invalid media checksum")
            if (
                not (asset.license_name or "").strip()
                or not web_url(asset.license_url)
                or not isinstance(raw.get("attribution"), str)
                or not raw["attribution"].strip()
            ):
                errors.append("missing license or attribution")
            if not web_url(asset.media_url):
                errors.append("missing durable media reference")
            if raw.get("artifact_path") and not relative_path(raw["artifact_path"]):
                errors.append("unsafe artifact-relative path")
            mappings = raw.get("claim_mapping", [])
            if not mappings or any(m.get("claim_id") not in claim_ids for m in mappings):
                errors.append("invalid claim-to-media mapping")
            if "activity_claims" in raw:
                linked = {m.get("claim_id") for m in mappings}
                if not asset.context_only or raw["activity_claims"] != [
                    f"C{i}" for i, c in enumerate(claims, 1) if c.claim_id in linked
                ]:
                    errors.append("unbound activity footage")
            use = raw.get("visual_use") or {}
            if use.get("segments") and asset.context_only:
                from topics.visual_roles import ILLUSTRATIONS

                if (
                    package.get("audience_version") != 1
                    or use.get("role") not in ILLUSTRATIONS
                    or not use.get("query_ids")
                    or use.get("concept") != asset.context_only
                    or not raw.get("activity_claims")
                    or any(
                        m.get("relation") != "illustration"
                        or m.get("verified_fact_depiction") is not False
                        for m in mappings
                    )
                ):
                    errors.append("unbound illustration or implied direct evidence")
            elif asset.context_only:
                setting_ids = {
                    c.claim_id
                    for c in claims
                    if re.search(rf"\b{re.escape(asset.context_only)}s?\b", c.text, re.I)
                }
                if any(
                    m.get("claim_id") not in setting_ids
                    or m.get("relation") != "setting_only"
                    or m.get("verified_fact_depiction") is not False
                    for m in mappings
                ):
                    errors.append("contextual footage cannot depict the claim")
            # A durable manifest remains valid after the runner's old local file disappears.
            asset.local_path = asset.local_path or "manifest-only"
            assets.append(asset)
        except ValueError:
            errors.append("invalid media metadata")
    if len(distinct_accepted(assets)) < (
        POLICY.draft_assets if package.get("review_draft") is True else POLICY.preferred_assets
    ):
        errors.append("fewer than three distinct accepted licensed assets")
    if errors:
        raise PackageError("; ".join(errors))
    return package
