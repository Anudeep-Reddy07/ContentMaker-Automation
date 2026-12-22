"""Thin Phase 1 adapter: preserve its scoring, licensing and provenance gates."""

import asyncio
import re
from pathlib import Path
from urllib.parse import urlsplit

from core.pipeline import Phase1Pipeline, PipelineOptions, visual_queries
from core.schemas import LicenseStatus
from scrapers import build_providers
from topics.assets import distinct_accepted


def queries(topic, claims):
    return visual_queries(
        topic.primary_subject,
        " ".join(c.text for c in claims if c.central and c.verification_status == "Supported"),
    )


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
        # Environment-only imagery may supplement the subject, never replace it.
        direct = [a for a in assets if not a.context_only]
        assets = direct + [a for a in assets if a.context_only][:1] if direct else []
        for asset in assets:
            data = asset.model_dump(mode="json", exclude={"thumbnail_b64", "raw", "frames"})
            if data["media_type"] == "video":
                data["frame_evidence"] = [
                    f.model_dump(
                        include={"timestamp_s", "semantic_score", "subject_score", "quality_score"}
                    )
                    for f in asset.frames
                    if f.is_duplicate_of is None
                ]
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
            data["attribution"] = asset.attribution
            data["artifact_path"] = str(
                Path(asset.local_path).relative_to(self.config.output_dir / self.run_id)
            )
            result.append(data)
        return result
