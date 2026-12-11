"""Shared accepted-asset deduplication without loading the retrieval pipeline."""

from core.schemas import Decision, LicenseStatus
from media.deduplicator import Deduplicator


def distinct_accepted(candidates):
    dedup, accepted = Deduplicator(), []
    for candidate in candidates:
        if (
            candidate.decision != Decision.ACCEPTED
            or candidate.license_status != LicenseStatus.VERIFIED
        ):
            continue
        if not candidate.local_path or not candidate.content_sha256 or not candidate.phash:
            continue
        args = dict(
            url=candidate.media_url, content_sha256=candidate.content_sha256, phash=candidate.phash
        )
        if dedup.check(**args).is_duplicate:
            continue
        dedup.register(candidate_id=candidate.candidate_id, **args)
        accepted.append(candidate)
    return accepted
