"""Thin Phase 1 adapter: preserve its scoring, licensing and provenance gates."""

import asyncio
from pathlib import Path

from core.pipeline import Phase1Pipeline, PipelineOptions
from core.schemas import Decision, LicenseStatus
from media.deduplicator import Deduplicator
from scrapers import build_providers


def queries(topic, claims):
    return list(
        dict.fromkeys(
            [topic.primary_subject]
            + [topic.primary_subject + " " + c.text for c in claims if c.central]
        )
    )[:3]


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
                    async with semaphore, asyncio.timeout(30):
                        items = await provider.search(query, limit=6)
                    for item in items:
                        if item.license_status == LicenseStatus.VERIFIED:
                            candidates[item.media_url] = dict(
                                provider=name,
                                candidate_id=item.candidate_id,
                                license=item.license_name,
                                title=item.title,
                            )
                except Exception as exc:
                    errors.append(f"{name}: {type(exc).__name__}")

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

    async def retrieve(self, topic, claims):
        context = " ".join(c.text for c in claims if c.central)
        report, _path = await Phase1Pipeline(
            self.config,
            PipelineOptions(
                topic=topic.title,
                category=topic.category,
                subject=topic.primary_subject,
                context=context,
                max_results=6,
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
        for asset in assets:
            data = asset.model_dump(mode="json", exclude={"thumbnail_b64", "raw", "frames"})
            # Phase 1 establishes subject relevance; it does not establish visual entailment.
            data["claim_mapping"] = [
                dict(claim_id=c.claim_id, relation="subject_context", verified_fact_depiction=False)
                for c in claims
                if c.central
            ]
            data["attribution"] = asset.attribution
            data["artifact_path"] = str(
                Path(asset.local_path).relative_to(self.config.output_dir / self.run_id)
            )
            result.append(data)
        return result
