# ContentMaker Automation

Start a manual **ContentMaker production** run with `generate_and_validate` for
an automatically researched, narrated and edited vertical Short. It runs on an Ubuntu
CPU runner and checks the authenticated destination with a simulated private request.
The review archive contains the MP4, music and narration stems, thumbnail choices,
captions, sources and credits. New productions must run at least 40 seconds and
finish before 60 seconds.

[Story clarity and visual review](docs/phase77.md) ·
[Story production and recovery](docs/phase76.md) ·
[Audiovisual editing](docs/phase75.md) ·
[Publishing safeguards](docs/phase7.md) ·
[Research validation](docs/phase2-final-validation.md)

## Standalone media engine

The pipeline takes a topic, generates deterministic subject-focused search queries,
searches several media providers concurrently, downloads bounded previews, verifies
licenses and file integrity, detects duplicates, scores the actual pixels with
CLIP ViT-B/32 (ONNX Runtime, CPU), and applies hard acceptance gates before ranking.
Everything runs on a standard GitHub-hosted Ubuntu runner with **no API keys, no GPU
and no paid services**.

---

> **Delivery report:** [`docs/DELIVERY.md`](docs/DELIVERY.md) collects the measured
> results, acceptance-criteria status and known issues in one place.
> **Phase 1.1 validation report:** [`docs/PHASE1.1-REPORT.md`](docs/PHASE1.1-REPORT.md)
> covers the provenance gate, held-out and video benchmarks, scraping comparison
> and GitHub Actions measurements.

## 1. What it does

```
topic ─► query plan ─► provider search (bounded concurrency, per-provider budget)
      ─► license gate ─► bounded download ─► technical validation
      ─► duplicate detection ─► CLIP scoring (semantic + subject + quality + composition)
      ─► hard gates ─► weighted ranking ─► JSON + self-contained HTML report
```

Guarantees encoded in the code and covered by tests:

* **No silent fallback.** If the ONNX model cannot be initialised the run fails with
  `ModelError`. Metadata-only scoring does not exist.
* **Licensing is an eligibility gate.** Unknown, non-commercial, no-derivatives,
  share-alike and all-rights-reserved media are rejected before scoring.
* **Subject identity is checked, not assumed.** Confusable subjects are negative
  prompts; a candidate where the confusable matches more strongly is rejected as a
  subject mismatch even if it is beautiful and topical.
* **Gates are never relaxed to fill a result count.** Insufficient media is reported
  as such.
* **Provider failures are isolated.** A timeout, 429 or crash marks one provider
  degraded and the run continues.
* **Unknown metadata stays unknown.** Nothing is invented; `null` means unknown.

---

## 2. Quick start (local)

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), FFmpeg/FFprobe.

```bash
uv sync                                  # installs pinned, locked dependencies
uv run python -m scripts.setup_models    # downloads + verifies the CLIP ONNX model (~580 MB)
uv run python -m scripts.run_phase1 \
  --topic "How axolotls regenerate their limbs" \
  --category Animals \
  --max-results 5
```

Open `outputs/<run_id>/report.html` for the review report.

### CLI options

| Option | Meaning |
|---|---|
| `--topic` | required; the subject of the search |
| `--category` | `Animals`, `Space`, `Science`, `History`, `Geography`, `Technology`, `Nature`, `Stories` |
| `--subject` | explicit subject / named entity (disambiguates ambiguous topics) |
| `--context` | extra context added to contextual queries |
| `--excluded` | comma-separated subjects to exclude (also negative prompts) |
| `--scene` | optional scene description |
| `--max-results` | maximum accepted results to keep |
| `--media-type` | `image`, `video` or `both` |
| `--offline` | do not download the model; fail if it is missing |
| `--quiet` | warnings/errors only on the console |

### Optional provider keys

```bash
cp .env.example .env
# PEXELS_API_KEY=...      (free)
# PIXABAY_API_KEY=...     (free)
```

Missing keys never fail the run: those providers are reported as `skipped`.

---

## 3. The visual model

| Property | Value |
|---|---|
| Model | **CLIP ViT-B/32** (OpenAI weights, ONNX export) |
| Source | `Xenova/clip-vit-base-patch32` on Hugging Face |
| Pinned revision | `6b7c523703ae26e39be4b03774966f8571c7f523` |
| License | **MIT** |
| Files | `onnx/vision_model.onnx` (335.4 MB), `onnx/text_model.onnx` (242.3 MB), `tokenizer.json` (2.1 MB) — **579.8 MB total** |
| Verified digests | `vision`: `fd6e1402a588279d1723c7534d4bcba5bc0b14b47dfab0e46f8c47b8270d7d40`<br>`text`: `3f6571f5bad13a97c469c1622e1cfc4d9aef78b79fdbfcff804ca357bfada8cc` |
| Runtime | ONNX Runtime CPUExecutionProvider only |
| Preprocessing | resize shortest edge 224 (bicubic), center crop 224, CLIP mean/std |
| Tokenizer | the model's own `tokenizer.json` via the Rust `tokenizers` package (no PyTorch) |

`vision/model_manager.py` downloads from the pinned revision, verifies SHA-256,
caches files on disk, and opens **one session per encoder** for the whole run.
`scripts/setup_models.py --record` also stores the digests in SQLite.

> **No PyTorch in production.** The model is pre-exported; `vision/model_manager.py`
> only uses `onnxruntime` and `numpy`. No conversion step is required.

---

## 4. Media providers

| Provider | Key | Media | Notes / limitations |
|---|---|---|---|
| Wikimedia Commons | none | image, video | per-file license from `extmetadata`; PDF/SVG/TIFF excluded; some files are GFDL/share-alike and are rejected |
| Openverse | none | image | no video endpoint exists (verified); anonymous access is rate limited and 401/403/429 degrade the provider rather than crash |
| NASA Image and Video Library | none | image, video | images are public domain unless third-party markers appear; **videos are treated as unverified** (they often embed third-party footage/music) |
| Internet Archive (approved-site adapter) | none | image, video | only items with an explicit reusable `licenseurl`; metadata fetched per item |
| Pexels | free key | image, video | skipped when `PEXELS_API_KEY` is absent |
| Pixabay | free key | image, video | skipped when `PIXABAY_API_KEY` is absent |

Provider health, per-provider budget, query count, error strings and elapsed time are
recorded in `provider_stats.json` and shown in the HTML report.

**Budget allocation:** the candidate budget is split proportionally to configured
weights, then results are interleaved round-robin across providers so one provider
cannot dominate the pool purely by volume. Unused capacity is not silently
reassigned to unrelated subjects — it is used for refinement rounds only when the
precise queries come up short.

---

## 5. Automatic web discovery (and its honest limit)

`scrapers/web_scraper.py` implements:

* a single tested HTML extractor covering `<img>` (including `srcset`, lazy
  `data-*` attributes), `<picture>/<source>`, `<video>`/`<source>`, Open Graph,
  Twitter cards, `<link rel="image_src">`, JSON-LD (`contentUrl`, `embedUrl`,
  `thumbnailUrl`, nested objects) and explicit download links;
* explicit license detection (`rel="license"`, `<link rel="license">`,
  `<meta name="license">`) — a page with no explicit license is **not** accepted;
* Scrapy-based fetching that **obeys robots.txt** and runs in a subprocess so
  Twisted never fights the async pipeline;
* a site registry in `config/providers.yaml` (`web_registry`) with two adapter
  types: documented JSON search APIs (`internet_archive`) and approved HTML search
  pages (`html_search_page`);
* Playwright/Chromium rendering used **only** when a site entry opts in
  (`render_js: true`) and the registry allows it, with a robots.txt check first.

### Documented limitation

**Unrestricted general-web search is not implemented.** Google/Bing/DuckDuckGo
scraping requires paid APIs or violates provider terms, so it is neither implemented
nor used as a hidden dependency. Web discovery therefore runs through:

1. the three documented keyless media APIs,
2. the Internet Archive's documented search API,
3. any explicitly approved site added to the registry (search endpoint + license rule).

If you add a site to the registry, you are responsible for confirming that its terms
permit automated access. Nothing in this project bypasses authentication, CAPTCHAs or
anti-bot protections.

---

## 6. Licensing policy

Accepted: public domain, CC0, CC BY (any version), Pexels License, Pixabay Content
License.

Rejected: non-commercial, no-derivatives, share-alike (GFDL/FAL/CC BY-SA — the
obligations are unresolved for this reuse), all-rights-reserved, editorial-only, and
anything unrecognised. Unknown is **never** accepted.

Attribution text (creator, license, source page) is preserved on every accepted
candidate for later publishing phases.

Per-asset metadata is always used; a provider is never assumed safe as a whole. NASA
items with third-party markers (ESA, universities, wire services, copyright notices)
are marked unverified.

---

## 7. Scoring and gates

See **[docs/SCORING.md](docs/SCORING.md)** for formulas, scales and the calibration
method. Weights (configurable):

```yaml
semantic_relevance: 0.40
subject_accuracy:   0.30
visual_quality:     0.15
composition:        0.10
uniqueness:         0.05
```

Thresholds are **derived from labelled samples**, not invented:
`scripts/calibrate_thresholds.py` scores 33 labelled Commons images (17 positives,
16 confusable negatives across axolotl/Saturn/Titanic/Eiffel topics), fits the
similarity mapping and picks the subject gate by balanced accuracy. Results are
written into `config/scoring.yaml` with date, sample count and method.

---

## 8. Resource budgets

Starting assumptions (configurable in `config/settings.yaml`):

```yaml
max_search_candidates: 120
max_image_candidates: 60
max_video_candidates: 12
max_frames_per_video: 5
max_concurrent_requests: 6
max_image_size_mb: 15
max_video_size_mb: 50
max_final_results: 10
pipeline_timeout_minutes: 20
```

Cost control: previews are downloaded for analysis and full-resolution files only for
shortlisted candidates; cheap metadata filters run before any download; CLIP text
embeddings are computed once per run and cached; image inference is batched; videos
are streamed to disk and sampled (never loaded whole); FFmpeg threads are limited;
temporary files are removed after the run.

---

## 9. Database, caching and ephemerality

SQLite (`data/phase1.sqlite3`) stores runs, queries, candidates, provider stats,
license metadata, content hashes, embeddings, scoring results, rejection reasons,
model versions and benchmark results. Embedding cache keys include the model id,
pinned revision and content hash, so a model change invalidates dependent entries.
License cache entries expire (`license_cache_ttl_days`) instead of being trusted
forever.

GitHub Actions runners are ephemeral: caches and artifacts are **not** durable
database storage. Download `phase1-output-*` artifacts and keep the SQLite file
elsewhere if you need history. FAISS is deliberately not used — SQLite is sufficient
at Phase 1 scale.

---

## 10. Outputs

```
outputs/<run_id>/
├── accepted/                  # shortlisted files (full resolution when available)
├── accepted_media.json
├── rejected_media.json
├── uncertain_media.json
├── provider_stats.json
├── performance.json
├── report.json
├── report.html                # self-contained, embedded previews
└── execution.log
```

The HTML report shows, per candidate: preview (or sampled video frames), topic,
title, provider, source URL, license/attribution, every score component, raw CLIP
cosine values, subject-verification status, final rank, and the concrete rejection
reason for rejected items. All untrusted text is HTML-escaped; API keys are redacted
from logs and never written to reports.

---

## 11. GitHub Actions

### `ci.yml` — runs on push/PR

Locked dependency install with uv, `ruff format --check`, `ruff check`, config
validation, unit tests and mocked integration tests. No network, no model, no secrets.

### `phase1-test.yml` — manual (`workflow_dispatch`) only

Inputs: topic, category, context, max results, media type, benchmark mode and
benchmark batch. Steps: checkout → uv/Python 3.12 → dependency cache → install →
FFmpeg/system libs → model cache → download/verify model → run pipeline or benchmark →
upload reports + shortlisted media as artifacts → job summary → cleanup.

Permissions are `contents: read` only, the workflow has a 45-minute timeout, and it is
not triggered by pull requests, so repository secrets are never exposed to untrusted
code.

To run it: **Actions → phase1-test → Run workflow**, enter a topic and category.

---

## 12. Testing

```bash
uv run pytest -q                                   # unit + mocked integration
uv run pytest tests/integration -q                 # controlled fixtures, offline
uv run pytest -q -m "not live"                     # same, explicit
```

**146 tests** across unit and integration suites, all passing offline in 2.6 s
(measured locally; `uv run pytest`).

Coverage highlights: config validation, query generation and ambiguity, provider
response parsing, missing API keys, license decisions, download size/SSRF/MIME
enforcement, image and video validation, dedupe (URL/SHA/pHash), embedding
normalization and cache invalidation, scoring math, every hard gate, report escaping,
database lifecycle, overall pipeline timeout, preview-download budget, and end-to-end
runs with mocked providers and a stub embedding engine.

CI (`.github/workflows/ci.yml`) installs FFmpeg so the video-validator and
frame-extraction tests execute there too.

Tests deliberately caught two real bugs during development: a list-vs-string join
that silently dropped every NASA image, and an aggressive threshold that collapsed
semantic scores at 1.0.

---

## 13. Benchmark

`tests/benchmark_topics.yaml` defines 15 topics across 8 categories, including
deliberately hard cases (ferrofluid, submarine eruptions, the Great Molasses Flood,
the dancing plague of 1518).

```bash
uv run python -m scripts.benchmark --all                     # all topics
uv run python -m scripts.benchmark --group 1 --groups 3      # batched for CI limits
uv run python -m scripts.benchmark --topics "Mantis shrimp"   # one topic
```

Outputs `outputs/benchmark-<ts>/benchmark.json`, `benchmark.md` and
`review_sheet.csv` (a labelling sheet). Precision@5 is only reported when
ground-truth labels exist; otherwise it is explicitly **pending**.

Labels live in `tests/fixtures/benchmark_labels.yaml` (topic → URL substring →
`true`/`false`). Add labels for the accepted assets, then recompute metrics for a
finished benchmark without re-downloading anything:

```bash
uv run python -m scripts.benchmark --evaluate-only outputs/benchmark-20261208-184609
```

---

## 14. Known limitations

1. **No general web search.** Only documented APIs and explicitly approved sites
   (see §5).
2. **CLIP is not an identity recogniser.** It compares descriptions; for rare or
   visually similar subjects identity can remain uncertain, in which case candidates
   are surfaced as *uncertain* rather than accepted.
3. **Calibration is small.** 33 labelled images across 4 topics. Thresholds should be
   re-derived as labelled data grows.
4. **NASA videos are rejected by default** because their reuse rights are not
   established by metadata.
5. **Openverse/Commons rate limits** can degrade provider results on a busy runner.
6. **Video coverage without keys is thin** (Wikimedia/Internet Archive PD video only).
7. **Landscape media is scored for vertical-crop suitability, not re-framed** —
   cropping happens in a later phase.
8. **Human review is still required** before any publishing use.

---

## 15. Repository layout

```
.
├── .github/workflows/{ci,phase1-test}.yml
├── config/{settings,providers,scoring,subjects}.yaml
├── core/{config,schemas,logging,exceptions,pipeline}.py
├── discovery/query_builder.py
├── scrapers/{base,wikimedia,openverse,nasa,pexels,pixabay,web_scraper,browser}.py
├── media/{downloader,validator,licensing,deduplicator,frame_extractor}.py
├── vision/{model_manager,preprocessing,embeddings,semantic_scorer,quality_scorer,ranker}.py
├── database/{connection,repository}.py + schema.sql
├── reporting/reports.py
├── scripts/{run_phase1,benchmark,setup_models,calibrate_thresholds}.py
├── tests/{unit,integration,fixtures,benchmark_topics.yaml}
├── docs/SCORING.md
├── models/            (git-ignored model weights)
├── outputs/           (git-ignored run artifacts)
└── data/              (git-ignored SQLite + calibration images)
```

---

## 16. Measured results

All numbers below were measured on this machine (macOS, Apple Silicon, Python 3.12,
ONNX Runtime CPU). **GitHub Actions has not executed this pipeline yet** — see §18.

### 16.1 Calibration

| Metric | Value |
|---|---|
| Labelled samples | 33 (17 positive, 16 confusable negative), 4 topics |
| Derived CLIP bounds | `min=0.2659`, `max=0.3377` |
| Derived semantic gate | 0.668 |
| Derived subject gate | 0.602 (balanced-accuracy gain 1.0 on this set) |
| Positive subject score median | 0.856 (negatives 0.289) |

### 16.2 Live benchmark (5 of 15 topics, images, max 5 per topic)

| Topic | Category | Accepted | Candidates | Runtime | Precision@5 |
|---|---|---|---|---|---|
| How axolotls regenerate their limbs | Animals | 5 | 30 | 12.6 s | 1.00 |
| Saturn's hexagonal storm | Space | 5 | 54 | 18.9 s | 1.00 |
| Sinking of the Titanic | History | 4 | 55 | 19.1 s | 1.00 |
| Door to Hell gas crater | Geography | 5 | 39 | 13.4 s | 1.00 |
| The dancing plague of 1518 | Stories | 4 | 30 | 15.3 s | 0.50 |

* accepted assets: **23**, mean 4.6 per topic
* topics with ≥3 accepted assets: **5/5**
* **Precision@5 = 0.90** (21 of 23 accepted assets relevant; labelled by the
  implementer from a contact sheet, single reviewer)
* mean license rejection rate: 9% of discovered items
* median runtime **15.3 s**, max 19.1 s
* peak RSS **192–1103 MB** (the 1.1 GB peak is the run that had the model resident
  and the largest candidate set)
* labelled data: `tests/fixtures/benchmark_labels.yaml`; recompute with
  `uv run python -m scripts.benchmark --evaluate-only outputs/benchmark-<ts>`

Accepted examples: five distinct axolotls, five Saturn views, RMS Titanic at Cobh,
Darvaza crater at night.

### 16.3 Video path

`--media-type video --topic "Mantis shrimp"` downloaded a 148 s Internet Archive
video, sampled and scored 5 frames (7.4 s, 40.7 s, 74.0 s, 107.2 s, 140.5 s), and
correctly rejected it (animated cartoon, semantic 0.00) along with a 217 s octopus
video that exceeded the duration limit. No video was accepted on that topic — an
explicit `insufficient_media` result, with gates unchanged.

### 16.4 Targets vs actuals

| Target | Actual | Status |
|---|---|---|
| Precision@5 ≥ 90% on labelled held-out results | 0.90 on 5 topics, single reviewer | PASS (small sample; not held out from threshold design) |
| ≥80% of topics return ≥3 eligible assets | 5/5 on the subset; all 15 not run | PASS on subset / NOT TESTED on full set |
| Zero accepted assets with incompatible or unknown licence | 0 observed in every run | PASS |
| Single topic within 10 min | 12.6–19.1 s locally; Actions unmeasured | PASS locally / NOT TESTED on runner |
| Peak RAM < 5 GB | 1.10 GB max locally | PASS locally / NOT TESTED on runner |

---

## 17. Acceptance criteria status

| Criterion | Status | Evidence |
|---|---|---|
| Core pipeline works without API keys | **PASS** | all runs above used no keys; Pexels/Pixabay reported as `skipped` |
| Visual scoring on a standard GitHub-hosted CPU runner | **NOT TESTED** | runs on CPU only (ONNX Runtime CPUExecutionProvider); workflow written but never triggered |
| Real images and sampled video frames analysed | **PASS** | 100+ images scored; 5 video frames per clip with timestamps |
| Multiple content categories supported | **PASS** | Animals, Space, History, Geography, Stories exercised; 8 categories configured |
| Approved webpage media extraction | **PASS** | extractor unit-tested (img/srcset/lazy/video/OG/JSON-LD/anchor) + Internet Archive adapter live |
| Automatic discovery via supported search interfaces | **PASS** | Wikimedia/Openverse/NASA APIs + Internet Archive search; general web search intentionally absent |
| Incompatible/unknown licences rejected | **PASS** | 9–33% of discovered items rejected on licence; 0 accepted with unverified licence |
| Incorrect/irrelevant media rejected | **PASS (with caveat)** | wrong-subject rejections throughout; 2 false positives in the 1518 topic |
| Duplicate detection across providers | **PASS** | duplicates found in the Saturn run; cross-provider duplicate covered by integration test |
| Provider failures do not crash the pipeline | **PASS** | live Wikimedia 429s, Openverse 404s, timeouts isolated |
| Reports allow manual inspection | **PASS** | `report.html`, per-candidate previews/scores/reasons |
| Automated tests pass | **PASS** | see §12 |
| Actual GitHub Actions resource usage recorded | **NOT TESTED** | no remote repository was available to trigger the workflow |
| No paid services required | **PASS** | only free/keyless endpoints used |

### Additional limitations found by testing

* **Historical manuscripts defeat CLIP identity checks.** In the 1518 topic, a
  manuscript of an unrelated execution scene and an engraving of a different
  pilgrimage were accepted (subject scores 0.91/1.00). Prompt design cannot
  distinguish two medieval crowd illustrations; the honest mitigation is a
  captioning/OCR stage or stricter metadata corroboration, not a lower threshold.
* **Internet Archive licences are contributor-declared.** A YouTube-mirrored
  cartoon passed the licence gate (its IA metadata carries a licence URL) and was
  only stopped by visual scoring. Review IA-sourced assets before publishing.
* **Video supply without keys is thin.** Wikimedia + Internet Archive are the only
  keyless video sources; NASA video is rejected by policy and Openverse has no
  video endpoint.
* **Only 5 of the 15 benchmark topics were run** (single machine, rate limits). The
  remaining 10, the full-set Precision@5, and all GitHub Actions measurements are
  still pending.

---

## 18. Not built (Phase 2+)

Script generation, narration/TTS, subtitle timing, scene assembly, video rendering,
vertical reframing, and publishing. Phase 1 deliberately stops at “here are verified,
relevant, reusable assets, ranked, with reasons”.

## Phase 2

Automated topic discovery, evidence verification and media-aware selection are available through `uv run python -m scripts.run_phase2` and the manual **Phase 2 discovery and selection** workflow. See [Phase 2 setup, budgets and persistence](docs/phase2.md). Groq research needs `GROQ_API_KEY`; missing credentials safely defer research. No Phase 3 production functionality is included.
