# Phase 1 delivery report

* Project: AI content automation — media discovery, validation and visual scoring
* Scope delivered: **Phase 1 only** (no scripting, narration, subtitles, rendering or publishing)
* Date: 2026-12-09
* Verdict: **ready for review on a GitHub-hosted runner**, one caveat — see §11.

---

## 1. What works

A single command takes a topic, discovers candidate images/videos from free
sources, rejects anything with an unverifiable licence, downloads and validates the
files, deduplicates them, scores them locally with CLIP ViT-B/32 on ONNX Runtime
CPU, applies hard relevance gates, and writes JSON + HTML reports with per-candidate
scores and rejection reasons.

```bash
uv run python -m scripts.run_phase1 \
  --topic "How axolotls regenerate their limbs" --category Animals \
  --max-results 5 --media-type image
```

No API keys, no GPU, no paid services, no external inference server.

---

## 2. Structure

```
.github/workflows/   ci.yml (offline lint+tests), phase1-test.yml (dispatch-only live run)
config/              settings.yaml, providers.yaml, scoring.yaml, subjects.yaml
core/                config, schemas, logging, exceptions, pipeline (orchestrator)
discovery/           query_builder (deterministic queries, aliases, ambiguity, refinement)
scrapers/            wikimedia, openverse, nasa, pexels, pixabay, web_scraper (+IA adapter), browser
media/               downloader (SSRF/MIME/size), validator, licensing, deduplicator, frame_extractor
vision/              model_manager, preprocessing, embeddings, semantic_scorer, quality_scorer, ranker
database/            SQLite connection + repository (runs, candidates, scores, models)
reporting/           JSON/HTML/CSV report writers
scripts/             run_phase1, benchmark, setup_models, calibrate_thresholds
tests/               unit + integration (146 tests), benchmark topics, labels, calibration manifest
models/              pinned ONNX files (downloaded, checksum-verified; gitignored)
outputs/             per-run reports and accepted assets (gitignored)
```

---

## 3. Model

| Property | Value |
|---|---|
| Model | CLIP ViT-B/32 (`Xenova/clip-vit-base-patch32`, ONNX export) |
| Revision | `6b7c523703ae26e39be4b03774966f8571c7f523` |
| License | MIT |
| Files / size | `vision_model.onnx` 335.4 MB, `text_model.onnx` 242.3 MB, `tokenizer.json` 2.1 MB — **579.8 MB**, 595 MB on disk |
| Verified SHA-256 | vision `fd6e1402…d7d40`, text `3f6571f5…a8cc` (checked on every setup) |
| Runtime | ONNX Runtime CPUExecutionProvider, one session per encoder, fp32 |
| I/O | `pixel_values → image_embeds[512]`, `input_ids → text_embeds[512]` |

No PyTorch is installed or used; tokenization goes through the Rust `tokenizers`
package and the model's own `tokenizer.json`.

---

## 4. Providers and their limits

| Provider | Key | Media | Limitation |
|---|---|---|---|
| Wikimedia Commons | none | image, video | per-file licence from `extmetadata`; GFDL/share-alike rejected; frequent HTTP 429 (handled with Retry-After) |
| Openverse | none | **image only** | **no video endpoint exists** (verified live); anonymous rate limits |
| NASA Image & Video Library | none | image, video | images PD unless third-party markers; **videos unverified → rejected** |
| Internet Archive (approved-site adapter) | none | image, video | **licence is contributor-declared** and can be wrong |
| Pexels | optional | image, video | skipped without `PEXELS_API_KEY`; never crashes the run |
| Pixabay | optional | image, video | skipped without `PIXABAY_API_KEY`; never crashes the run |

---

## 5. Web discovery — what it does and does not do

Implemented: documented, keyless APIs (Wikimedia, Openverse, NASA), a documented
Internet Archive advanced-search adapter, and a Playwright/Chromium scraper for
**explicitly configured** approved sites (image/video tags incl. `srcset`, `data-src`,
lazy attributes, `<video>` sources, OpenGraph, JSON-LD, direct media links, with
robots.txt and rate limits).

**Not implemented, deliberately:** general web search. Google/Bing/Brave HTML
endpoints are protected by anti-bot measures; scraping them would break the "no
captcha/anti-bot bypass" rule and the licensing guarantee, because a search-result
page gives no trustworthy licence for the asset. The system therefore discovers
media only through interfaces that *state* a licence. This is the honest limit of
automatic web discovery in Phase 1, and it is documented in README §5 rather than
papered over.

---

## 6. How to run

**Local**

```bash
uv sync --frozen --all-groups
uv run python -m scripts.setup_models --verify     # or without --verify to download (579.8 MB)
uv run python -m scripts.run_phase1 --topic "Saturn's hexagonal storm" --category Space --max-results 5
uv run pytest                                       # 146 tests, offline
```

**GitHub Actions**

`phase1-test.yml` is `workflow_dispatch`-only with inputs (`topic`, `category`,
`max_results`, `media_type`, `benchmark_mode`, `benchmark_group`, `benchmark_groups`).
It installs FFmpeg, caches the model and uv dependencies, runs the pipeline or
benchmark, uploads `outputs/` plus the model/report metadata as artifacts, and
enforces `timeout-minutes: 45` and `contents: read`.

To use it: create a repository, push this tree, then **Actions → phase1-test → Run
workflow**. `.gitignore` keeps `models/`, `outputs/` and `data/` out of git.

---

## 7. Test results

* `uv run pytest` → **146 passed, 0 failed** in 2.63 s (unit + mocked integration, no network, no model).
* `uv run ruff check .` → clean; `uv run ruff format --check .` → clean.
* `uv lock --check` → lockfile satisfied.
* Both workflows parse as valid YAML and use least-privilege permissions.

The suite caught two real defects during development (a list-to-string join that
dropped every NASA image; a scoring path that saturated semantic scores at 1.0),
plus two after calibration: generic negative prompts being treated as positive
evidence by the test stub, and a preview-download budget that was configured but
not enforced. All four are fixed.

---

## 8. Live benchmark results

5 of the 15 configured topics, images, `--max-results 5`
(`outputs/benchmark-20261208-184609/`):

| Topic | Category | Accepted | Candidates | Runtime | Precision@5 |
|---|---|---|---|---|---|
| How axolotls regenerate their limbs | Animals | 5 | 30 | 12.6 s | 1.00 |
| Saturn's hexagonal storm | Space | 5 | 54 | 18.9 s | 1.00 |
| Sinking of the Titanic | History | 4 | 55 | 19.1 s | 1.00 |
| Door to Hell gas crater | Geography | 5 | 39 | 13.4 s | 1.00 |
| The dancing plague of 1518 | Stories | 4 | 30 | 15.3 s | 0.50 |

* **23 accepted**, mean 4.6/topic, **5/5 topics ≥3 assets**, **Precision@5 = 0.90**
  (21/23 labelled relevant by the implementer, single reviewer).
* Mean licence-rejection rate: 9 % of discovered items; **0 accepted assets with an
  unverified licence** in any run.
* Calibration: 33 labelled images (17 positive, 16 confusable negative), 4 topics →
  semantic gate 0.668, subject gate 0.602, CLIP normalisation `[0.2659, 0.3377]`.
* Video path (`Mantis shrimp`, `--media-type video`): 148 s clip downloaded, frames at
  7.4/40.7/74.0/107.2/140.5 s scored, cartoon rejected (semantic 0.00), 217 s octopus
  clip rejected on duration → honest `insufficient_media`, gates untouched.

---

## 9. Resources (measured locally, macOS Apple Silicon)

| Metric | Value |
|---|---|
| Runtime per topic | 12.6–19.1 s (benchmark); 66 s for a 57-candidate run; 39–79 s for first-run video |
| Peak RSS | 192–1103 MB (model loaded: ~1.0–1.1 GB) |
| Disk | model 595 MB; per run < 60 MB (previews + accepted assets; temp cleaned) |
| Model download | 579.8 MB once, cached by Actions |
| CPU | 4 threads for ONNX inference (configurable) |

GitHub Actions equivalents are **not measured** (see §11).

---

## 10. Known issues

1. **Historical manuscripts defeat CLIP.** Two false positives in the 1518 topic: an
   unrelated execution manuscript (subject 0.91) and a different pilgrimage engraving
   (subject 1.00). Fix requires captioning/OCR or stricter metadata corroboration, not
   a threshold tweak.
2. **Internet Archive licences are self-declared.** A YouTube-mirrored cartoon passed
   the licence gate and was only stopped by visual scoring.
3. **Thin video supply without keys** (Wikimedia + IA only; NASA videos rejected by policy).
4. **Openverse has no video API** — corrected after live testing.
5. **Calibration is small** (33 images) and thresholds are tuned on it; the measured
   0.90 precision is therefore not a held-out estimate.
6. **Only 5/15 benchmark topics were run**; the full-set precision is unknown.
7. **Wikimedia 429s** occasionally force a preview-quality asset (recorded as a warning).

---

## 11. Acceptance criteria

| Criterion | Status | Evidence |
|---|---|---|
| Works with no API keys | **PASS** | every run above used none |
| Visual scoring on GitHub-hosted CPU runner | **NOT TESTED** | no remote repo was available to trigger `phase1-test.yml`; verified on local CPU only |
| Real images and video frames analysed | **PASS** | 100+ images, 5 frames/clip with timestamps |
| Multiple categories | **PASS** | Animals, Space, History, Geography, Stories |
| Approved-page media extraction | **PASS** | extractor unit tests + live IA adapter |
| Automatic discovery via supported interfaces | **PASS** | Wikimedia/Openverse/NASA APIs + IA search |
| Incompatible/unknown licences rejected | **PASS** | 9–33 % rejected; 0 unverified accepted |
| Irrelevant media rejected | **PASS (caveat)** | 2 false positives; both documented |
| Cross-provider duplicate detection | **PASS** | duplicates found in Saturn run; integration test |
| Provider failures isolated | **PASS** | live 429s, Openverse 404s, timeouts |
| Reports inspectable | **PASS** | `report.html`, `accepted_media.json`, `report.json` |
| Automated tests pass | **PASS** | 146 passed |
| Actions resource usage recorded | **NOT TESTED** | requires a triggered workflow |
| No paid services | **PASS** | keyless endpoints only |
| Precision@5 ≥ 90 % | **PASS (0.90, small single-reviewer sample)** | §8 |
| ≥80 % topics with ≥3 assets | **PASS on 5-topic subset**, full set NOT TESTED | §8 |
| Zero incompatible/unknown licences accepted | **PASS** | §8 |
| Runtime under 10 min/topic | **PASS locally** (≤79 s), runner NOT TESTED | §9 |
| Peak RAM under 5 GB | **PASS locally** (1.10 GB), runner NOT TESTED | §9 |

---

## 12. Report paths

| Artifact | Path |
|---|---|
| Benchmark reports | `outputs/benchmark-20261208-184609/{benchmark.json,benchmark.md,review_sheet.csv}` |
| Per-topic run (accepted assets + HTML) | `outputs/<run_id>/` (e.g. `outputs/20261208-185531-e384-sinking-of-the-titanic/`) |
| Relevance labels | `tests/fixtures/benchmark_labels.yaml` |
| Calibration evidence | `outputs/calibration/`, `tests/fixtures/calibration_manifest.yaml` |
| Scoring documentation | `docs/SCORING.md` |
| User documentation | `README.md` §1–18 |

`accepted_media.json` embeds thumbnails, so the accepted shortlist can be reviewed
without the original downloads.

---

## 13. Readiness

Phase 1 is complete against the written requirements, with the corrections found by
testing folded in. The single unverified area is **execution on GitHub-hosted
runners** — the workflow is written, parsed and permission-scoped, but has never run
on Actions because this project has no remote repository yet. Push it, dispatch
`phase1-test` with the axolotl topic, and check the artifact for the measured
timings before treating the resource numbers as runner numbers.

Phase 2 (scripting, narration, subtitles, rendering, publishing) has not been started
and is explicitly out of scope.
