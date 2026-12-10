# Phase 2: discovery, research and media-aware selection

Phase 2 extends the existing SQLite database and calls the existing Phase 1 providers and pipeline. It does not generate scripts, narration, subtitles, renders or publications.

```sh
uv sync --frozen --all-groups
uv run python -m scripts.run_phase2 --category Animals,Science,Space --candidates 24 --selected 3
```

Set `GROQ_API_KEY` in the environment, or in GitHub Actions repository Secrets. Optional provider keys retain their Phase 1 names. Set `GROQ_MODEL` (environment or Actions repository variable) to override `config/topics.yaml`. The default is `openai/gpt-oss-20b`; availability is checked against `/openai/v1/models` before making a completion request. Groq currently lists this model in its [supported models](https://console.groq.com/docs/models). Free account eligibility and organization quotas are controlled by Groq; use a free-tier account and inspect its [limits](https://console.groq.com/docs/rate-limits). No paid provider or model fallback exists. A missing key, unavailable model, quota exhaustion or invalid response defers unfinished work.

Use `--research-budget`, `--media-budget`, `--request-budget` and `--token-budget` to bound work. Retries count against request and conservative token reservations. Successful responses replace reservations with reported usage. Unknown usage remains reserved. Requests, reported tokens, reservations and cache hits appear in `performance.json`. Model-list GETs are not completion requests. Batch assessments use at most six candidates per request. Response caches include model, schema, instructions and input in their key.

Categories, Wikipedia seeds, RSS feeds, credible publishers and weights are configuration, not an enum. The default audience is general educational viewers. Wikipedia search/category APIs and RSS provide candidates; Pageviews supplies a supporting popularity signal. Editorial Groq scores are subjective, not measured engagement probabilities. Title, subject, fuzzy title and installed local CLIP text embeddings prevent duplicates. CLIP is conservative and optional for topic deduplication; it remains mandatory for Phase 1 media scoring. Broad topics and unsupported sensational stories are filtered by structured assessment.

Research follows existing source links and Wikipedia's supported search/extlinks API. Credibility uses an explicit host-to-publisher registry, including shared owners. Page retrieval checks robots, redirects and public network addresses, fails closed on denied access, bounds page size, and rejects detected paywalls. Trafilatura removes page furniture. Publication dates and authors are retained when available. The LLM receives untrusted evidence, never executable instructions. URL membership and excerpt containment are checked deterministically, followed by a separate entailment review. Central claims require two credible independent origins; publisher, canonical URL, authorship, attribution links, shared DOI and copied-text checks conservatively collapse syndication. This is evidence-assisted verification, not a guarantee that every scientific or historical assertion is true. Missing or disputed central evidence prevents selection. Only Supported claims enter the package's verified-claims list; other claims retain their uncertainty separately.

Media preflight searches Phase 1 providers and inspects license metadata. Only the highest-ranked researched candidates enter a bounded number of full Phase 1 runs. Licensing, provenance, actual image/frame scoring and perceptual deduplication remain Phase 1 responsibilities. Phase 2 requires at least three accepted distinct assets, including hashes and local references. Videos are allowed but images suffice. Media-to-claim mappings explicitly indicate subject context, not proof that an asset depicts the factual event.

Outputs are written to `outputs/<run_id>/` with discovered/shortlisted/research/selected/rejected JSON, packages, HTML report, performance metrics and an execution log. Full Phase 1 artifacts live under that run's `media/` directory. Checkpoints and database writes preserve completed evidence when later work fails. Deferred topics have a 24-hour retry cooldown; interrupted nonterminal work is recoverable next run. Previously selected/published topics stay excluded. `published` is reserved for future phases.

## Durable state on GitHub Actions

Run **Phase 2 discovery and selection** manually. No schedule is installed. All refs share one concurrency group. Only the Phase 2 job receives `contents: write`. Dispatch values reach the shell through quoted environment variables.

The workflow restores `state.json` from the dedicated `phase2-state` branch, then saves compact topic/evidence/selection metadata with a fast-forward-only push. A failed restore prevents a save, so network failures cannot erase history. Saving validates a restore into a fresh database before pushing. The state branch contains only the JSON snapshot; no videos, image files, model weights, secrets, article bodies or replaceable caches. Citation excerpts and publication/source metadata remain available. The default state cap is 40 MB; exceeding it fails explicitly rather than silently discarding history. State branch commits are retained; archive old history deliberately if the project outgrows this approach.

Actions Cache stores replaceable dependencies/models only. Reports/media use 14-day Actions artifacts, so download packages and assets for longer retention. The state branch preserves references and history, not permanent media storage. Local state restoration intentionally replaces Phase 2 tables; it preserves Phase 1 tables. CLI equivalents:

```sh
uv run python -m scripts.phase2_state restore
uv run python -m scripts.phase2_state save
```

## Focused validation and limitations

Tests use mocked external services and a real temporary bare Git remote to check separate-checkout persistence. They cover migration preservation, normalization, duplicates/retry, extraction/robots, independent sources, citation forgery, structured responses, timeouts/rate limits/budgets, media gates and end-to-end packages. All original 186 tests must remain passing.

Live Wikipedia access may be blocked or rate limited; RSS continues and shortfalls are reported. Discovery does not promise a candidate count if sources cannot supply it. Credibility registries and independence heuristics intentionally favor false deferrals over unsupported acceptance. Search coverage is bounded to existing links and Wikipedia interfaces; there is no general web-search service. Groq credentials are required for real research and selection validation. A successful no-key workflow proves discovery, safe deferral and persistence, not end-to-end readiness for Phase 3.
