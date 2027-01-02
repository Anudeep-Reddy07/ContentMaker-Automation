"""Thin Phase 1 adapter: preserve its scoring, licensing and provenance gates."""

import asyncio
import os
import re
from copy import deepcopy
from pathlib import Path
from urllib.parse import unquote, urlsplit

from core.pipeline import Phase1Pipeline, PipelineOptions, visual_queries
from core.schemas import LicenseStatus
from media.licensing import classify_license
from scrapers import build_providers
from scrapers.wikimedia import ArticleImages, SpeciesImages
from topics.assets import distinct_accepted, location_matches, species_identity


def queries(topic, claims):
    return visual_queries(
        topic.primary_subject,
        " ".join(c.text for c in claims if c.central and c.verification_status == "Supported"),
    )


def activity_query(claims, segments, *, locations=False):
    """Translate a stated activity into a filmable action, never an asserted event."""
    # Use only the text of claims supporting an actual non-opening beat.
    used = {key for line in segments[1:] for key in line.claim_ids}
    for pattern, query in (
        (r"chatbots?|texting|messaging|typing", "hands typing on laptop"),
        (r"snorkeling|snorkelling", "snorkeling underwater"),
        (r"stargazing|telescope", "looking through telescope"),
        (r"excavation|excavating", "archaeological excavation"),
        (r"microscope|microscopy", "scientist using microscope"),
    ):
        for key, claim in claims.items():
            if key in used and (match := re.search(rf"\b({pattern})\b", claim["text"], re.I)):
                term = match[0].lower()
                return (
                    query,
                    term,
                    [k for k, c in claims.items() if re.search(rf"\b{term}s?\b", c["text"], re.I)],
                )
    if locations:
        # Prefer a recurring physical setting with usable time on the timeline.
        choices = []
        for keyword, query in (
            ("river", "flowing river"),
            ("ocean", "open ocean waves"),
            ("forest", "forest canopy"),
            ("glacier", "glacier ice"),
            ("pack ice", "floating sea ice"),
            ("reef", "coral reef"),
            ("grassland", "grassland"),
            ("volcano", "volcano"),
            ("rainforest", "rainforest"),
            ("wetland", "wetlands"),
            ("desert", "desert landscape"),
        ):
            keys = [
                k
                for k, c in claims.items()
                if k in used and re.search(rf"\b{keyword}s?\b", c["text"], re.I)
            ]
            if keys:
                span = sum(
                    len(s.text.split()) for s in segments[1:] if set(s.claim_ids).intersection(keys)
                )
                choices.append((span, (query, keyword, keys)))
        if choices:
            return max(choices)[1]
    return None


def activity_bindings(claims, segments, cue):
    """Distribute illustrative cutaways over distinct, explicitly mentioned activities."""
    _, term, keys = cue
    if term in {"forest", "rainforest", "ocean", "river", "pack ice"}:
        # The spoken line may use an equivalent name, but the package gate
        # requires the literal setting in each approved claim, in claim order.
        # An extra alias-only mapping would invalidate the *whole* asset.
        source = dict(context_only=term, activity_claims=keys)
        keys = [
            k
            for k, c in claims.items()
            if re.search(rf"\b{re.escape(term)}s?\b", c["text"], re.I)
            and (
                k in keys
                or (
                    any(
                        re.search(rf"\b{re.escape(term)}s?\b", ref["excerpt"], re.I)
                        for ref in c.get("supporting", [])
                    )
                    and any(
                        k in s.claim_ids and location_matches(source, s.text) for s in segments[1:]
                    )
                )
            )
        ]
    groups = [(term, keys)]
    if term in {"chatbot", "chatbots"}:
        # Only in an explicit digital conversation. Talking in person doesn't
        # justify showing a keyboard, nor is it footage of the actual study.
        used = {key for line in segments[1:] for key in line.claim_ids}
        chat = [
            k
            for k, c in claims.items()
            if k in used
            and k not in keys
            and re.search(r"\bchatting\b", c["text"], re.I)
            and re.search(r"\b(?:chatgpt|AI|online|text)\b", c["text"], re.I)
        ]
        if chat:
            groups.insert(0, ("chatting", chat))
    return [
        dict(
            context_only=word,
            activity_claims=ids,
            claim_mapping=[
                dict(
                    claim_id=claims[k]["claim_id"],
                    relation="setting_only",
                    verified_fact_depiction=False,
                )
                for k in ids
            ],
        )
        for word, ids in groups
    ]


def asset_record(asset, root):
    data = asset.model_dump(mode="json", exclude={"thumbnail_b64", "raw", "frames"})
    if data["media_type"] == "video":
        data["frame_evidence"] = [
            f.model_dump(
                include={"timestamp_s", "semantic_score", "subject_score", "quality_score"}
            )
            for f in asset.frames
            if f.is_duplicate_of is None
        ]
    data["attribution"] = asset.attribution
    data["artifact_path"] = str(Path(asset.local_path).resolve().relative_to(root.resolve()))
    return data


async def event_images(config, repository, client, output, topic):
    """One small pass over event illustrations with the normal Phase 1 gates."""
    url = urlsplit(topic.get("source_url", ""))
    source = config.providers.providers.get("wikimedia")
    if (
        not source
        or not source.enabled
        or url.hostname != "en.wikipedia.org"
        or not url.path.startswith("/wiki/")
    ):
        return []
    name = unquote(url.path.removeprefix("/wiki/"))
    if not name or "|" in name or len(name) > 250:
        return []
    root = output.resolve().relative_to(config.output_dir.resolve())
    cfg = deepcopy(config)
    # Supplementary downloads are optional. Repeated 429 waits on originals
    # can lose even the files already validated by Phase 1 to the outer timer.
    cfg.settings.http.retries = 0
    cfg.settings.http.read_timeout_s = min(12, cfg.settings.http.read_timeout_s)
    cfg.settings.limits.max_concurrent_requests = min(
        2, cfg.settings.limits.max_concurrent_requests
    )
    cfg.settings.discovery.max_queries = 1
    cfg.settings.discovery.max_refinement_rounds = 0
    cfg.settings.limits.max_image_candidates = min(14, cfg.settings.limits.max_image_candidates)
    cfg.settings.limits.pipeline_timeout_minutes = min(
        2, cfg.settings.limits.pipeline_timeout_minutes
    )
    event = topic.get("original_discovery_subject") or name.replace("_", " ")
    species = species_identity(topic)
    if species:
        event = species[0]
        provider = SpeciesImages(source, cfg.settings, client, species[1])
    else:
        provider = ArticleImages(source, cfg.settings, client, name)
    report, _ = await Phase1Pipeline(
        cfg,
        PipelineOptions(
            topic=event,
            subject=event if species else topic["primary_subject"],
            category=topic["category"],
            context=event,
            media_type="image",
            max_results=6,
            disable_web_discovery=True,
            run_id=f"{root}/media/event",
        ),
        repository=repository,
        providers={"wikimedia": provider},
    ).run()
    return [
        asset_record(asset, output)
        for asset in distinct_accepted(report.accepted)
        if not asset.context_only
        and asset.subject_status == "verified"
        and asset.attribution_text
        and asset.source_page_url
        and asset.license_url
        and classify_license(asset.license_name, asset.license_url).allowed
    ]


async def activity_clips(config, repository, output, query, *, retry_hd=False):
    """One bounded Phase 1 video-only pass when the subject pool contains only similar photos."""
    config = deepcopy(config)
    limits = config.settings.limits
    limits.max_video_candidates = min(6, limits.max_video_candidates)
    limits.pipeline_timeout_minutes = min(4, limits.pipeline_timeout_minutes)
    config.settings.discovery.max_queries = min(3, config.settings.discovery.max_queries)
    root = output.resolve().relative_to(config.output_dir.resolve())
    report, _ = await Phase1Pipeline(
        config,
        PipelineOptions(
            topic=query,
            subject=query,
            media_type="video",
            max_results=3,
            disable_web_discovery=True,
            run_id=f"{root}/media/activity-hd" if retry_hd else f"{root}/media/activity",
        ),
        repository=repository,
    ).run()
    result = []
    for asset in distinct_accepted(report.accepted):
        license = classify_license(asset.license_name, asset.license_url)
        if (
            asset.context_only
            or not license.allowed
            or not asset.license_url
            or not asset.source_page_url
            or not asset.attribution_text
            or (license.requires_attribution and not (asset.creator or "").strip())
        ):
            continue
        item = asset_record(asset, output)
        if item.get("subject_status") != "verified" or len(item.get("frame_evidence", [])) < 3:
            continue
        result.append(item)
    return result[:2]


class Media:
    def __init__(self, config, repository, client, run_id):
        self.config, self.repository, self.client, self.run_id = config, repository, client, run_id
        self.last_report = {}
        self.providers = build_providers(config.settings, client, config)

    async def preflight(self, topic, claims):
        candidates, errors = {}, []
        semaphore = asyncio.Semaphore(4)

        async def search_provider(name, provider):
            for query in queries(topic, claims):
                try:
                    async with semaphore, asyncio.timeout(10):
                        items = await provider.search(query, limit=6)
                    for item in items:
                        if item.license_status == LicenseStatus.VERIFIED:
                            candidates[item.media_url] = dict(
                                provider=name,
                                media_type=getattr(item, "media_type", "unknown"),
                                candidate_id=item.candidate_id,
                                license=item.license_name,
                                title=item.title,
                                visual_hint=urlsplit(getattr(item, "source_page_url", None) or "")
                                .path.rstrip("/")
                                .split("/")[-1][:100],
                            )
                except Exception as exc:
                    errors.append(f"{name}: {type(exc).__name__}")
                    if isinstance(exc, TimeoutError):
                        break

        await asyncio.gather(
            *(search_provider(name, provider) for name, provider in self.providers.items())
        )
        return dict(
            eligible_estimate=len(candidates),
            candidates=list(candidates.values()),
            providers={
                name: dict(
                    enabled=cfg.enabled,
                    available=name in self.providers,
                    requires_key=cfg.requires_key,
                )
                for name, cfg in self.config.providers.providers.items()
            },
            errors=errors,
            queries=queries(topic, claims),
        )

    async def visual_preflight(self, queries):
        """One metadata-only sample per proposed role. These are leads, never approvals."""
        from core.schemas import MediaType
        from topics.visual_roles import label, words

        estimates = {}
        for raw in queries[:2]:
            name = " ".join(re.findall(r"[a-z]+", raw.casefold())[:5])
            if not words(name) or name in estimates:
                continue
            available = set()
            for provider in ("pexels", "pixabay", "wikimedia"):
                if provider not in self.providers:
                    continue
                try:
                    async with asyncio.timeout(6):
                        rows = await self.providers[provider].search(
                            name, limit=6, media_type=MediaType.VIDEO
                        )
                    available.update(
                        item.candidate_id
                        for item in rows
                        if item.media_type == MediaType.VIDEO
                        and item.license_status == LicenseStatus.VERIFIED
                        and words(name).intersection(words(label(item.model_dump())))
                    )
                except Exception:
                    continue
                if len(available) >= 3:
                    break
            estimates[name] = sorted(available)
        return estimates

    async def retrieve(self, topic, claims):
        context = " ".join(
            c.text for c in claims if c.central and c.verification_status == "Supported"
        )
        report, _path = await Phase1Pipeline(
            self.config,
            PipelineOptions(
                topic=topic.title,
                category=topic.category,
                subject=topic.primary_subject,
                context=context,
                max_results=10 if os.getenv("CONTENTMAKER_STORY") == "1" else 6,
                run_id=f"{self.run_id}/media/{topic.topic_id}",
            ),
            repository=self.repository,
        ).run()
        self.last_report = dict(
            counts=getattr(report, "counts", {}),
            provider_stats=[s.model_dump() for s in getattr(report, "provider_stats", [])],
            gates=getattr(report, "gate_summary", {}),
            warnings=getattr(report, "warnings", []),
        )
        assets = distinct_accepted(report.accepted)
        result = []
        # Environment-only imagery may supplement the subject, never replace it.
        direct = [a for a in assets if not a.context_only]
        assets = direct + [a for a in assets if a.context_only][:1] if direct else []
        for asset in assets:
            data = asset_record(asset, self.config.output_dir / self.run_id)
            # Phase 1 establishes subject relevance; it does not establish visual entailment.
            data["claim_mapping"] = [
                dict(
                    claim_id=c.claim_id,
                    relation="setting_only" if asset.context_only else "subject_context",
                    verified_fact_depiction=False,
                )
                for c in claims
                if c.central
                and c.verification_status == "Supported"
                and (
                    not asset.context_only
                    or re.search(rf"\b{re.escape(asset.context_only)}s?\b", c.text, re.I)
                )
            ]
            result.append(data)
        return result
