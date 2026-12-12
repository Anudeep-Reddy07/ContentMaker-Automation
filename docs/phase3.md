# Phase 3: grounded scripts and storyboards

Phase 3 consumes actual Phase 2 packages. It does not generate audio, align captions, render effects or publish videos.

Run locally with `uv run python -m scripts.run_phase3 --input <package.json-or-artifact-directory> --run-id <identifier>`. The manually dispatched `phase3-test.yml` downloads a specified Phase 2 Actions artifact, restores the existing durable state branch and invokes the same entry point. Default inputs use the actual Enceladus run 48759750638. No topic discovery or CLIP inference is needed when accepted files are already archived.

The pipeline validates the Phase 2 handoff, restores/checksums available licensed media, optionally extracts additional facts from archived source bodies through the existing adaptive evidence verifier, generates three hooks and a compact or fuller script, plans visuals, independently reviews every hook/title/angle/segment/visual purpose, then builds deterministic provisional scenes and lossless subtitle groups. Factual support, identifiers, licenses, duration and coverage are hard gates. Editorial scores are heuristics, not retention predictions.

Only accepted claim text authorizes narration facts: extra details in an evidence excerpt are not automatically approved. Claim/media IDs are assigned deterministically as C1/M1 and retain original identities in the content brief. No source quotation or URL reproduction is requested from the storytelling model. Enrichment selects evidence IDs and materializes exact source excerpts. A numerical guard rejects values absent from approved claim text; a conservative causal guard rejects explanations without explicit causal evidence. The final review audits every approved claim as well as the script. If enrichment fails, the original approved claims remain usable for a shorter story.

Generation normally needs three successful Groq calls; enrichment adds up to two. The shared existing Groq client accounts for every attempt, including retries and unknown usage. Default attempt/token limits are 12/25,000. At most two correction passes are permitted. Numbers and units must be written as spoken words; the deterministic estimator adds punctuation, long-word allowance and a two-second safety margin. It never speeds narration up to squeeze in more material. The default production estimate is at most 55 seconds, with a configurable hard cap of 60. Actual audio duration and aligned subtitle timestamps remain mandatory downstream checks.

All images default to contextual use. Without reliable coordinates, requested risky crops fall back to contained framing. Full labels and aspect ratios are preserved. Motion and transitions use bounded declarative presets; no executable code is accepted. Transitions occupy scene time and cannot extend it. Subtitle groups preserve the exact ordered narration token sequence, record selective emphasis and leave word timing pending actual audio alignment.

The existing `production_status` table stores script_generating/script_ready/script_deferred and compact intermediate/final JSON. No schema migration is needed. A thirty-minute lease blocks overlapping work; expired or deferred work resumes successful stages. Ready packages require explicit `--force` to regenerate. Shared workflow concurrency protects the same `phase2-state` branch and publication history is unchanged. Large media stay in artifacts, not state/Git.

Outputs live under `outputs/phase3/<run_id>/<topic_id>/`, including input/content/evidence, hooks/script/narration, scenes, subtitles, audio planning, media manifest, quality review, production package, performance, log and an escaped HTML storyboard with actual media. A ready production package is emitted only after validation; no package causes the workflow acceptance command to fail. Diagnostics and state are still saved.

Missing media are recovered with the existing bounded secure downloader, robots checks, byte/type caps and exact checksums. Changed files are rejected. Other accepted assets may be used if at least three remain. The tool does not silently replace changed content or renew uncertain licensing claims.

## Deferred optimization backlog

- Broader category-aware research providers and additional-source enrichment fallback. Current enrichment deliberately prefers archived evidence and falls back to a shorter supported story.
- New Phase 1 replacement retrieval when fewer than three archived/durable assets remain; current behavior is truthful deferral.
- More precise document-level source tiers and Wikipedia publication dates.
- Advanced subject localization, video discovery and CLIP changes.
- Automated claim-specific visual entailment; current imagery is conservatively contextual.
- Global resource management beyond existing stage/workflow budgets.
- Provider-specific long-term license renewal and media manifest archival beyond artifact retention.
- More sophisticated subtitle phrase/name grouping and culturally specific narration styles.

Live outcomes belong in the Phase 3 validation report, not this implementation description.
