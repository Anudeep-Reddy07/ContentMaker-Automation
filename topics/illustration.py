"""Bounded beat-level retrieval reusing Phase 1 scoring, rights and download checks."""

import asyncio
import hashlib
import json
import tempfile
import time
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import httpx
import numpy as np

from core.exceptions import PipelineError, ProviderRateLimited
from core.pipeline import Phase1Pipeline, PipelineOptions, continuous_window
from core.schemas import LicenseStatus, MediaCandidate, MediaType
from media.downloader import SafeDownloader
from media.licensing import classify_license
from scrapers import build_providers
from topics.assets import distinct_accepted
from topics.media import asset_record
from topics.visual_roles import (
    HUMAN,
    ILLUSTRATIONS,
    cues,
    historical,
    label,
    safe_substitute,
    use_of,
    words,
)
from vision.embeddings import EmbeddingEngine
from vision.model_manager import ClipModelManager
from vision.ranker import Ranker

# The engine remains shared across concepts, with one persistent embedding cache.
MAX_CONCEPTS = 16
MAX_DOWNLOADS = 26
MAX_BYTES = 440 * 1024 * 1024
MAX_CLIPS = 16
SEARCH_SECONDS = 195


class Results:
    """Use the already searched provider results once inside normal Phase 1."""

    max_queries = 1

    def __init__(self, rows):
        self.rows = rows

    async def search(self, query, *, limit, media_type):
        return [m for m in self.rows if m.media_type == media_type][:limit]


def attach(clip, cue, topic, draft, claims):
    result = dict(clip, visual_use=use_of(cue, topic, clip))
    cited = {c for s in draft.segments if s.segment_id in cue.segments for c in s.claim_ids}
    if cue.role in ILLUSTRATIONS:
        result.update(context_only=cue.query, activity_claims=[k for k in claims if k in cited])
    result["claim_mapping"] = [
        dict(
            claim_id=c["claim_id"],
            relation="illustration" if cue.role in ILLUSTRATIONS else "subject_context",
            verified_fact_depiction=False,
        )
        for k, c in claims.items()
        if k in cited
    ]
    return result


def metadata_rank(item, cue):
    hits = words(label(item.model_dump())) & words(cue.query)
    detail = min(1, (item.width or 0) / 1080, (item.height or 0) / 1920)
    return (
        0.5 * len(hits) / max(1, len(words(cue.query)))
        + 0.25 * detail
        + 0.2 * (5 <= (item.duration or 0) <= 23)
        + 0.05 * bool(item.preview_url)
    )


def cue_order(options, topic=None):
    """First visit every beat. Keep both the setup and the payoff in a bounded pass."""
    # Posed stock people cannot play historical actors. Prefer the concrete
    # setting shared by several lines over re-enactment searches.
    ordered = sorted(
        options,
        key=lambda c: (
            bool(topic and historical(topic) and HUMAN.search(c.query)),
            not c.representative,
            c.role != "direct",
            -len(c.segments),
            c.role == "environment",
        ),
    )
    return ordered[:MAX_CONCEPTS]


async def discover(cfg, client, options, topic, log):
    """Provider-local pacing and backoff. A quota response stops that provider only."""
    results = defaultdict(list)
    limits = {"pexels": MAX_CONCEPTS, "pixabay": MAX_CONCEPTS, "wikimedia": 6}

    async def search(name, provider):
        for cue in options[: limits[name]]:
            stats = dict(provider=name, concept=cue.query, role=cue.role, eligible=0)
            log.append(stats)
            try:
                async with asyncio.timeout(9):
                    items = await provider.search(cue.query, limit=12, media_type=MediaType.VIDEO)
                stats["hits"] = len(items)
                for item in items:
                    if (
                        item.media_type != MediaType.VIDEO
                        or item.license_status != LicenseStatus.VERIFIED
                        or not item.license_url
                        or not item.source_page_url
                        or not classify_license(item.license_name, item.license_url).allowed
                    ):
                        stats["rights_or_type"] = stats.get("rights_or_type", 0) + 1
                        continue
                    if (item.duration and item.duration < 3) or (item.height and item.height < 540):
                        stats["too_small"] = stats.get("too_small", 0) + 1
                        continue
                    if not safe_substitute(
                        item.model_dump(),
                        topic,
                        cue.role,
                        cue.query,
                        representative=cue.representative,
                    ):
                        stats["identity_or_risk"] = stats.get("identity_or_risk", 0) + 1
                        continue
                    results[cue.query].append(item)
                    stats["eligible"] += 1
            except (PipelineError, httpx.HTTPError, OSError, TimeoutError, ValueError) as exc:
                stats["error"] = type(exc).__name__
                if (
                    isinstance(exc, ProviderRateLimited)
                    or sum(1 for r in log if r["provider"] == name and r.get("error")) >= 2
                ):
                    break

    providers = build_providers(cfg.settings, client, cfg)
    await asyncio.gather(*(search(n, providers[n]) for n in limits if n in providers))
    return results


def fair_rank(items, score):
    """Rank within each provider before allowing another result from the same source."""
    groups = defaultdict(list)
    for m in items:
        groups[m.provider].append(m)
    return [
        m
        for _, _, m in sorted(
            (
                (n, -score(m), m)
                for group in groups.values()
                for n, m in enumerate(sorted(group, key=score, reverse=True))
            ),
            key=lambda row: (row[0], row[1], row[2].candidate_id),
        )
    ]


async def preview(cfg, client, engine, options, found, folder, log):
    items = {}
    for cue in options:
        ranked = fair_rank(found[cue.query], lambda m, cue=cue: metadata_rank(m, cue))
        for m in ranked[:6]:
            if m.preview_url and len(items) < cfg.settings.limits.max_preview_downloads:
                items[m.candidate_id] = m
    if not items:
        return {}
    limit = asyncio.Semaphore(5)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        downloader = SafeDownloader(cfg.settings, client=client, temp_dir=Path(tmp))

        async def fetch(key, m):
            try:
                async with limit, asyncio.timeout(6):
                    result = await downloader.download(
                        m.preview_url, media_type=MediaType.IMAGE, max_bytes=1_200_000
                    )
                return key, result
            except (PipelineError, httpx.HTTPError, OSError, TimeoutError, ValueError):
                return None

        batch = [x for x in await asyncio.gather(*(fetch(k, m) for k, m in items.items())) if x]
        log.update(previews=len(batch), preview_bytes=sum(r.size_bytes for _, r in batch))
        if not batch:
            return {}
        vectors = {}
        for i in range(0, len(batch), 8):
            part = batch[i : i + 8]
            try:
                matrix = engine.encode_images([(r.path, r.sha256) for _, r in part])
                vectors.update(zip([k for k, _ in part], matrix, strict=True))
            except (PipelineError, ValueError, OSError):
                # A bad preview is never a rejection or a positive identity.
                continue
        return vectors


def prompts(concept):
    return [
        f"a photo of {concept}",
        f"video footage of {concept}",
        f"{concept} in motion",
        f"a documentary photograph of {concept}",
    ]


def shortlist(engine, options, found, vecs, seen, log):
    """Rank against the actual narrated concept. The independent frame gates still apply."""
    table = {}
    pool = []
    for cue in options:
        if not found[cue.query]:
            continue
        text = engine.encode_texts(prompts(cue.query))

        def rank(m, cue=cue, text=text):
            score = metadata_rank(m, cue)
            key = m.candidate_id
            if key in vecs:
                raw = float(np.max(text @ vecs[key]))
                log["similarities"].setdefault(cue.query, {})[key] = round(raw, 4)
                # Only rank previews here. Use no pass threshold on a single thumbnail.
                score += 8 * (raw - 0.29)
            return score

        table[cue.query] = fair_rank(found[cue.query], rank)
    # Offer each beat a turn but reserve some of the first download window
    # for different views of the named subject before generic backgrounds.
    ordered = sorted(
        options, key=lambda c: (not c.representative, c.role != "direct", -len(c.segments))
    )
    subjects = [c for c in ordered if c.representative or c.role == "direct"][:4]
    for batch in [subjects, subjects, *([ordered] * 6)]:
        for cue in batch:
            available = table.get(cue.query, [])
            while available:
                item = available.pop(0)
                if item.media_url in seen or item.candidate_id in seen:
                    continue
                seen.update((item.media_url, item.candidate_id))
                pool.append((cue, item))
                break
    return pool


def binding_key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:14]


def write_cache(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def moving_evidence(asset, output, scoring):
    """A slow pan can preserve the coarse hash of a frame for several seconds.

    Require observed motion between distinct samples AND the ordinary continuous
    semantic gates on those exact frames. Do not change Phase 1's duplicate log.
    """
    from scripts.shots import SAMPLE_HZ, _best, _scan

    raw = asset_record(asset, output)
    if len(raw["frame_evidence"]) >= 3 or len(asset.frames) < 3:
        return raw
    if len({f.phash for f in asset.frames if f.phash}) < 3:
        return raw
    test = asset.model_copy(deep=True)
    analysis = _scan(Path(asset.local_path), dict(raw, visual_use={"motion_check": True}))
    seen = set()
    for frame in test.frames:
        if frame.is_duplicate_of is not None and frame.phash and frame.phash not in seen:
            lo = round((frame.is_duplicate_of - analysis.start) * SAMPLE_HZ)
            hi = round((frame.timestamp_s - analysis.start) * SAMPLE_HZ)
            if 0 <= lo < hi <= len(analysis.flow) and hi - lo >= 3:
                camera, subject, change = analysis.flow[lo:hi].T
                active = ((camera > 0.55) | (subject > 0.85)) & (change >= 0.25)
                if active.mean() >= 0.5 and change.max() < 48:
                    frame.is_duplicate_of = None
        seen.add(frame.phash)
    group = continuous_window(test.frames, Ranker(scoring), True)
    if not group or not _best(analysis, 1.6, []):
        return raw
    test.frames = group
    test.clip_window = (group[0].timestamp_s, group[-1].timestamp_s - group[0].timestamp_s)
    result = asset_record(test, output)
    result["motion_recheck"] = "flow_between_distinct_hashes"
    return result


def reuse_verified(folder, output, previous, lookup, topic, config, seen):
    """Recover only approved files of the same reviewed concept, never a rejected frame."""
    for entry in previous.get("evaluated", []):
        cue = lookup.get(entry["query"])
        if (
            not cue
            or entry.get("id") in seen
            or not (
                entry.get("accepted") or entry.get("reasons") == ["insufficient_distinct_frames"]
            )
        ):
            continue
        directory = (folder / entry["folder"]).resolve()
        src = directory / "accepted_media.json"
        if not directory.is_relative_to(folder.resolve()) or not src.is_file():
            continue
        for row in json.loads(src.read_text()):
            if row["candidate_id"] != entry["id"] or row["media_url"] in seen:
                continue
            file = (directory / "accepted" / Path(row["local_path"]).name).resolve()
            if (
                not file.is_relative_to(directory)
                or not file.is_file()
                or hashlib.sha256(file.read_bytes()).hexdigest() != row["content_sha256"]
                or not safe_substitute(
                    row, topic, cue.role, cue.query, representative=cue.representative
                )
            ):
                continue
            clip = MediaCandidate.model_validate(dict(row, local_path=str(file)))
            rights = classify_license(clip.license_name, clip.license_url)
            if (
                clip.decision != "accepted"
                or clip.license_status != LicenseStatus.VERIFIED
                or clip.subject_status != "verified"
                or clip.context_only
                or not clip.attribution_text
                or not clip.license_url
                or not rights.allowed
                or (rights.requires_attribution and not clip.creator)
            ):
                continue
            raw = moving_evidence(clip, output, config.scoring)
            if len(raw["frame_evidence"]) >= 3:
                seen.update((clip.candidate_id, clip.media_url))
                yield dict(query=cue.query, item=raw, recovered=True)


async def footage(config, repository, client, output, topic, plan, draft, claims, media):
    cfg = deepcopy(config)
    cfg.settings.http.retries = 0
    cfg.settings.http.read_timeout_s = min(cfg.settings.http.read_timeout_s, 10)
    cfg.settings.discovery.max_queries = 1
    cfg.settings.discovery.max_refinement_rounds = 0
    root = output.resolve().relative_to(cfg.output_dir.resolve())
    folder = output / "media" / "director"
    folder.mkdir(parents=True, exist_ok=True)
    proposed = cues(topic, draft.segments, plan["concepts"], claims)
    options = cue_order(proposed, topic)
    target = folder / "index.json"
    key = binding_key([topic["topic_id"], [vars(c) for c in options], cfg.scoring_hash()])
    log = dict(binding=key, searches=[], evaluated=[], similarities={}, accepted=[], bytes=0)
    lookup = {c.query: c for c in proposed}
    seen = {a[k] for a in media for k in ("candidate_id", "media_url")}
    if target.is_file():
        previous = json.loads(target.read_text())
        if previous["binding"] == key:
            log = previous
        else:
            write_cache(folder / ("previous-" + binding_key(previous) + ".json"), previous)
            log["accepted"] = list(
                reuse_verified(folder, output, previous, lookup, topic, cfg, seen)
            )
            seen.update(e["id"] for e in previous["evaluated"])
    clips = []
    for record in log["accepted"]:
        cue = lookup.get(record["query"])
        item = record["item"]
        path = (output / item["artifact_path"]).resolve()
        if (
            cue
            and path.is_relative_to(output.resolve())
            and path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == item["content_sha256"]
        ):
            clips.append(attach(item, cue, topic, draft, claims))
            seen.update((item["candidate_id"], item["media_url"]))
    if log.get("finished") and len(clips) == len(log["accepted"]):
        return clips
    started = time.monotonic()
    manager = ClipModelManager(cfg.settings, model_dir=cfg.model_dir)
    manager.ensure_files(download=False)
    engine = EmbeddingEngine(cfg.settings, manager, repository=repository)
    found = await discover(cfg, client, options, topic, log["searches"])
    vectors = await preview(cfg, client, engine, options, found, folder, log)
    seen.update(m["id"] for m in log["evaluated"] if not m.get("accepted"))
    queue = shortlist(engine, options, found, vectors, seen, log)
    write_cache(target, log)
    accepted = Counter(x["query"] for x in log["accepted"])
    while queue and len(log["evaluated"]) < MAX_DOWNLOADS and len(clips) < MAX_CLIPS:
        if log["bytes"] >= MAX_BYTES or time.monotonic() - started > SEARCH_SECONDS:
            break
        cue, first = queue.pop(0)
        if accepted[cue.query] >= max(2, len(cue.segments)):
            continue
        rows = [first]
        # Two per request batch uses parallel downloads and one text embedding pass.
        if len(log["evaluated"]) + 1 < MAX_DOWNLOADS and len(clips) + 1 < MAX_CLIPS:
            match = next((i for i, (c, _) in enumerate(queue) if c == cue), None)
            if match is not None and (
                len(cue.segments) > 1 or len(options) <= 12 or len(log["evaluated"]) >= 6
            ):
                rows.append(queue.pop(match)[1])
        prefix = binding_key([key, cue.query, [m.candidate_id for m in rows]])
        event = dict(query=cue.query, role=cue.role, folder=prefix)
        by_provider = defaultdict(list)
        for m in rows:
            by_provider[m.provider].append(m)
        try:
            report, _ = await Phase1Pipeline(
                cfg,
                PipelineOptions(
                    topic=cue.query,
                    subject=cue.query,
                    scene=prompts(cue.query)[1],
                    media_type="video",
                    max_results=len(rows),
                    disable_web_discovery=True,
                    run_id=f"{root}/media/director/{prefix}",
                ),
                providers={n: Results(v) for n, v in by_provider.items()},
                http_client=client,
                engine=engine,
                repository=repository,
            ).run()
        except (PipelineError, httpx.HTTPError, OSError, ValueError) as exc:
            log["evaluated"].extend(
                dict(event, id=m.candidate_id, error=type(exc).__name__) for m in rows
            )
            write_cache(target, log)
            continue
        successful = set()
        exclusions = {}
        for asset in distinct_accepted(report.accepted):
            if (
                asset.subject_status != "verified"
                or not asset.attribution_text
                or not asset.license_url
                or asset.context_only
            ):
                exclusions[asset.candidate_id] = "missing_identity_or_attribution"
                continue
            license = classify_license(asset.license_name, asset.license_url)
            if not license.allowed or (license.requires_attribution and not asset.creator):
                exclusions[asset.candidate_id] = "rights"
                continue
            raw = moving_evidence(asset, output, cfg.scoring)
            if len(raw["frame_evidence"]) < 3:
                exclusions[asset.candidate_id] = "insufficient_distinct_frames"
                continue
            if not safe_substitute(
                raw, topic, cue.role, cue.query, representative=cue.representative
            ):
                exclusions[asset.candidate_id] = "misleading_substitute"
                continue
            successful.add(asset.candidate_id)
            clips.append(attach(raw, cue, topic, draft, claims))
            log["accepted"].append(dict(query=cue.query, item=raw))
            accepted[cue.query] += 1
        for m in rows:
            log["evaluated"].append(
                dict(
                    event,
                    id=m.candidate_id,
                    provider=m.provider,
                    source=m.source_page_url,
                    accepted=m.candidate_id in successful,
                    reasons=list(m.rejection_reasons)
                    or (
                        []
                        if m.candidate_id in successful
                        else [exclusions.get(m.candidate_id, "duplicate_or_uncertain")]
                    ),
                )
            )
        log["bytes"] += report.performance.download_bytes
        write_cache(target, log)
    log.update(finished=True, unevaluated=len(queue), seconds=round(time.monotonic() - started, 2))
    write_cache(target, log)
    return clips
