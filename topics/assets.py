"""Shared accepted-asset deduplication without loading the retrieval pipeline."""

import re
from urllib.parse import unquote, urlsplit

from core.schemas import Decision, LicenseStatus
from media.deduplicator import Deduplicator


def location_matches(asset, text):
    """A compound claim can include places belonging to different spoken beats."""
    place = asset.get("context_only")
    settings = {
        "forest": r"(?:rain)?forests?|woodlands?|tree canopy",
        "rainforest": r"(?:rain)?forests?|tree canopy",
        "ocean": r"oceans?|seas?|coast\w*|shore\w*|waves?",
        "pack ice": r"(?:pack|drifting|sea|floating) ice|floes?",
        "river": r"river\w*|stream\w*",
    }
    if not text or not asset.get("activity_claims") or place not in settings:
        return True
    return bool(re.search(rf"\b(?:{settings[place]})\b", text, re.I))


def species_identity(topic):
    """Only resolve a named animal when the article pairs it with a scientific name."""
    if topic.get("category") not in {"Animals", "Nature"}:
        return None
    subject = re.sub(
        r"\s+(?:migration|behavior|behaviour|reproduction|breeding|movement)$",
        "",
        topic.get("primary_subject", ""),
        flags=re.I,
    )
    if len(subject.split()) < 2:
        return None
    alias = re.search(
        rf"\b(?i:{re.escape(subject)})s?\s+\(([A-Z][a-z]{{2,}} [a-z]{{3,}})\)",
        topic.get("description", "")[:550],
    )
    return (subject, alias[1]) if alias else None


def same_species(asset, identity):
    """Require independent attribution metadata. A query is not an identification."""
    name, species = identity
    label = " ".join(
        [asset.get("title") or "", asset.get("description") or "", *(asset.get("tags") or [])]
    )
    terms = {w.removesuffix("s") for w in re.findall(r"\w+", label.casefold())}
    return species.casefold() in label.casefold() or all(
        w.removesuffix("s") in terms for w in re.findall(r"\w+", name.casefold())
    )


def modern_stand_in(asset, subject=""):
    """Contemporary stock of a person or vehicle can falsely identify an event participant."""
    if asset.get("provider") not in {"pexels", "pixabay", "unsplash"}:
        return False
    label = " ".join(
        [
            asset.get("title") or "",
            asset.get("description") or "",
            unquote(urlsplit(asset.get("source_page_url") or "").path).replace("_", " "),
        ]
    )
    for place, other in (("arctic", "antarctic"), ("antarctic", "arctic")):
        if re.search(rf"\b{place}a?\b", subject, re.I) and re.search(
            rf"\b{other}a?\b", label, re.I
        ):
            return True
    return bool(
        re.search(
            r"\b(?:icebreaker|ship|boat|vessel|airplane|plane|helicopter|aircraft|tank|soldier|troop|rescue|sailor|crew|hiker|tourist|protester|train|truck)s?\b",
            label,
            re.I,
        )
    )


def repeat_scans(media, root):
    """Detect alternate scans/crops of an archival print that evade whole-image pHash."""
    import cv2
    import numpy as np

    orb = cv2.ORB_create(nfeatures=350)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    known, duplicates = [], set()
    for m in media:
        if m["media_type"] != "image":
            continue
        gray = cv2.imread(str(root / m["artifact_path"]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        scale = 480 / max(gray.shape)
        points, descriptors = orb.detectAndCompute(cv2.resize(gray, None, fx=scale, fy=scale), None)
        if len(points) < 25:
            continue
        xy = np.float32([p.pt for p in points])
        for reference, prior in known:
            matches = [
                a
                for a, b in matcher.knnMatch(descriptors, prior, k=2)
                if a.distance < 0.73 * b.distance
            ]
            if len(matches) < 25:
                continue
            _, inliers = cv2.estimateAffinePartial2D(
                xy[[m.queryIdx for m in matches]],
                reference[[m.trainIdx for m in matches]],
                ransacReprojThreshold=3,
            )
            if inliers is not None and inliers.sum() >= max(20, len(matches) * 0.6):
                duplicates.add(m["candidate_id"])
                break
        else:
            known.append((xy, descriptors))
    return duplicates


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
