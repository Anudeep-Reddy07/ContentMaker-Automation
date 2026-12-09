# Phase 1.1 — validation and reliability report

* Project: AI content automation — media discovery, validation and visual scoring
* Scope: **Phase 1.1 only**. Phase 2 was not started.
* Date: 2026-12-10
* Thresholds: **unchanged**. `config/scoring.yaml` and the calibrated gates were not edited in this phase; all numbers below come from the existing gates.

Artifacts for every table are in `outputs/` (git-ignored) and were produced by the
commands quoted in each section.

---

## 1. Benchmark (15 original topics)

```bash
uv run python -m scripts.benchmark --all --media-type image --max-results 5 --evaluation-set main
# labels: tests/fixtures/benchmark_labels.yaml
uv run python -m scripts.benchmark --evaluate-only outputs/benchmark-main-20261209-192827 --evaluation-set main
```

| Metric | Value |
|---|---|
| Topics run | 15 / 15 (0 failures) |
| Topics with ≥3 accepted | 13 / 15 (86.7 %) |
| Accepted assets | 67 (mean 4.47/topic, acceptance rate 13.0 %) |
| Precision@5 / precision (all) | **0.985** (66/67) |
| Subject accuracy@5 | **0.985** (66/67) |
| Labelled accepted candidates | 67 / 67 (100 %) |
| Median / max runtime | 33.8 s / 118.0 s |
| Peak RSS (local, CPU) | 1532 MB |
| Mean licence-rejection rate | 15.5 % |

Per-topic accepted counts: axolotl 5, mantis shrimp 5, cheetah 5, Saturn 5,
Apollo 11 5, bioluminescence 5, ferrofluid 5, Titanic 4, Eiffel 5, Socotra 5,
Door to Hell 5, mechanical computers 5, underwater eruptions **1**, molasses 5,
dancing plague **2**.

Contact sheets for all 15 topics (accepted + rejected tiles) are in
`outputs/benchmark-main-20261209-192827/sheets/`.

**The one false positive** is `Detailed View of Erupting Nabro Volcano`
(Openverse) for *Underwater volcanic eruptions*: Nabro is an above-water
stratovolcano. It passed CLIP and the provenance gate does not cover natural
phenomena. It is labelled false rather than silently relabelled. The other
weak-coverage topic, the dancing plague, is covered in §2.

Provider contribution (all 15 topics):

| Provider | Discovered | Kept after licence/budget | Accepted |
|---|---|---|---|
| wikimedia | 435 | 172 | 42 |
| openverse | 323 | 290 | 25 |
| nasa | 106 | 73 | 0 |
| cleveland (new) | 53 | 35 | 0 |
| smk (new) | 15 | 14 | 0 |
| web:internet_archive | 15 | 11 | 0 |

## 2. Historical subject verification (provenance gate)

A metadata gate (`media/provenance.py`) now runs for History/Stories topics and
for subjects marked `provenance_sensitive`. Identity terms come from the query
plan's subject, canonical name, aliases and distinctive proper nouns/years in the
topic; generic medium words ("engraving", "photograph", "painting") and weak type
nouns are excluded. Classification:

* **authentic** — an identity term appears in the title/description, or ≥2
  independent secondary fields (tags, filename, URL) agree;
* **relevant_illustration** — a contextual term plus a historical medium;
* **generic_context** — contextual only; routed to **UNCERTAIN**, never accepted;
* **unrelated** — a distinctive confusable term is present; rejected.

No topic-specific hardcoded fixes were added. A second large AI model was not
added.

Effect on the Dancing Plague of 1518 (Phase 1 → Phase 1.1):

| | Phase 1 | Phase 1.1 |
|---|---|---|
| Accepted | 4 | 2 |
| False positives | 2 (Meulebeke pilgrimage engraving, unrelated execution manuscript) | **0** |
| Precision | 0.50 | **1.00** |
| Coverage | 4 accepted | 2 accepted (below the 3-asset target) |

The two false positives are now `generic_context` → `uncertain` with the reason
recorded in the report; the two accepted engravings name the dancing mania in
their metadata.

Gate activity across provenance-sensitive topics in the 15-topic run:
authentic 176, generic_context 39, not_applicable 271 (non-sensitive topics).
Examples: Titanic 18 authentic / 25 generic; Eiffel 42 / 5; Molasses 20 / 6;
Apollo 11 52 authentic; Door to Hell 24 authentic.

## 3. Held-out evaluation (not used for calibration)

```bash
uv run python -m scripts.benchmark --topics-file tests/heldout_topics.yaml \
  --media-type image --max-results 5 --evaluation-set heldout
```

| Metric | Value |
|---|---|
| Topics | 6 (coral bleaching, Vesuvius 79 AD, Roman aqueducts, Machu Picchu, narwhals, Wright flight) |
| Topics with ≥3 accepted | 6 / 6 (100 %) |
| Accepted / labelled | 29 / 29 |
| Precision@5 | **0.862** (25/29) |
| Subject accuracy@5 | 0.862 |
| Median / max runtime | 26.4 s / 33.3 s |

The four failures are all on **narwhals swimming under Arctic ice**: a painted
"Baby book" sign, a product box ("The Avenging Narwhal"), a museum specimen and a
historical book plate. The provenance gate is deliberately scoped to historical
identity topics, so illustration/specimen false positives remain for ordinary
animal topics — a real limitation, not hidden by relabelling. Held-out precision
is below the Phase 1 0.90 bar.

## 4. Video-only validation

```bash
uv run python -m scripts.benchmark --topics-file tests/video_topics.yaml \
  --media-type video --max-results 3 --evaluation-set video
```

| Topic | Accepted | Runtime | Downloaded |
|---|---|---|---|
| Axolotl swimming | 1 (`2023-08-18 ZOO LJUBLJANA Ambystoma mexicanum`, 15.5 s) | 16.0 s | 12.0 MB |
| Mantis shrimp | 0 | 48.6 s | 36.5 MB |
| Apollo 11 Moon landing | 0 | 179.3 s | 3.3 MB |
| Ferrofluid in a magnetic field | 0 | 247.5 s | 56.7 MB |
| Underwater volcanic activity | 1 (`Brimstone Vent - NOAA`, 102.2 s) | 74.0 s | 43.6 MB |
| Saturn's rings | 1 (`Saturn ring spokes PIA11144`, 10.0 s) | 196.5 s | 180.6 MB |

* Accepted videos: **3**, precision **1.0** (3/3 labelled), provider split
  Wikimedia 2 / Internet Archive 1.
* Topics with ≥3 accepted: **0/6** — video supply is thin, not a gate problem.
* Total download 332.7 MB; median 126.7 s, max 247.5 s; peak RSS 1018 MB.

Retrieval bugs found and fixed (each with a regression test):

1. Commons search was text-ranked and returned images that were then filtered
   out, so video queries discovered nothing. Video queries now append
   `filetype:video` (and image queries `filetype:bitmap`).
2. Commons reports `.ogv` as `application/ogg`; the downloader rejected it. Ogg
   is now sniffed/normalised to `video/ogg`, extension `.ogv`, and permitted.
3. Archive.org search always used `mediatype:(image OR movies)`; it is now
   scoped to `mediatype:movies` for video and includes the item runtime
   (`length`) so large movies can be segment-extracted.
4. `upload.wikimedia.org` rate-limits bursty downloads with 429; the downloader
   now honours `Retry-After` with bounded retries instead of losing the asset.

**Long-video handling.** Length is no longer a rejection: videos over
`max_video_duration_s` (180 s) are reduced to a bounded FFmpeg HTTP segment
(120 s, starting at 10 %, byte-capped) and the normal visual gates score the
frames. The source-duration cap was raised to 4 h so the 3 h restored Apollo 11
moonwalk can be sampled. This is covered by unit tests and an integration test
with a mocked segment, but **no long-video segment was accepted live**: during
the local run the Wikimedia upload CDN returned IP-level 429 (confirmed with both
custom and browser user agents via curl), so every segment attempt for the long
Apollo clips failed. The mechanism is therefore **NOT TESTED end-to-end live**.

The GitHub video run (below) did download, decode and accept a 15.5 s clip on a
clean runner IP in 54 s, which confirms the video path itself.

## 5. General web discovery and scraping

Three non-stock-media sources have working, keyless adapters with verifiable
reuse terms:

| Source | Method | Licence verification | Accepted in benchmarks |
|---|---|---|---|
| Cleveland Museum of Art | documented API | per-object CC0 flag | 0 (53 discovered) |
| SMK (National Gallery of Denmark) | documented API | per-object public-domain flag | 0 (15 discovered) |
| Internet Archive | documented JSON API | per-item `licenseurl` only | 1 video |

Museum matches were mostly stylistically unrelated (e.g. woodcuts of the god
Saturn, daggers for "cheetah"), so CLIP correctly rejected them; a genuinely
relevant print ("La Tour Eiffel") was rejected on semantics because the gates are
calibrated on photographs. Stylised historical artwork is a known gap.

**API-only vs API-plus-scraping** (same 3 topics, `tests/scrape_compare_topics.yaml`):

| Run | Accepted | Coverage | Precision | Discovered by media API | Discovered by site/page |
|---|---|---|---|---|---|
| API-only (`--api-only`) | 14 | 1.0 | 1.0 | 207 | — |
| API + scraping (`--enable-sites commons_search,commons_media_search`) | 13 | 1.0 | 1.0 | 129 | site API 15 (0 accepted), HTML page 0, Playwright 0 |

Automatic webpage discovery was exercised (not manually supplied URLs): the
robots-respecting scraper and the Playwright path both refused Wikimedia Commons
search URLs because `robots.txt` disallows `?search=`. Pixnio was evaluated and
rejected earlier for the same reason (`Disallow: /*?`). Because the page-level
licence on Commons is CC BY-SA (rejected by the licence gate), even a crawlable
page would not have produced eligible assets.

**Conclusion: scraping did not improve coverage.** No approved non-stock HTML
search page with both crawl permission and compatible per-asset licensing was
found; the three working non-stock adapters are APIs. Nothing was bypassed and no
unverifiable licence was accepted.

## 6. GitHub Actions

Workflows were executed on `ubuntu-24.04` free runners (2 vCPU), with **no
optional API keys** configured (`PEXELS_API_KEY` / `PIXABAY_API_KEY` empty; both
providers skipped). The workflow asserts `CPUExecutionProvider` and the complete
pipeline runs on the runner CPU with no external inference call.

| Run | Workflow | Result | Duration |
|---|---|---|---|
| 48399592601 | `ci` (push) | success | 60 s |
| 48399759435 | `phase1-test` cold cache, image | success | 75 s |
| 48400796479 | `phase1-test` warm cache, image | success | 75 s |
| 48401370931 | `phase1-test` warm cache, video | success | 131 s |

Measurements (step timing granularity is 1 s, as reported by the API):

| Measurement | Cold | Warm |
|---|---|---|
| Dependency install (`uv sync --frozen`) | 18 s | 18 s |
| CLIP model download/verify | 5 s | 2 s (cache hit `true`) |
| Pipeline wall time | 14.1 s | 13.1 s |
| Search / download / inference stages | 3.8 / 1.1 / 1.8 s | 3.4 / 0.6 / 1.6 s |
| Peak RSS | 962 MB | 937 MB |
| Peak temp disk (pipeline) | 6.8 MB | 6.8 MB |
| Model on disk | 580 MB | 580 MB |
| Media downloaded | 4.3 MB | 4.3 MB |
| Artifact size (`phase1-output-*`) | 4.6 MB | 4.6 MB |
| Images analysed | 22 | 22 |

Video run: 54.2 s pipeline, 12.0 MB downloaded, 2 videos / 10 frames analysed,
1 accepted, peak RSS 930 MB, peak disk 17.7 MB.

Model: `Xenova/clip-vit-base-patch32`, revision
`6b7c523703ae26e39be4b03774966f8571c7f523`, MIT, 579.8 MB, hashes verified
(`scripts.setup_models --verify`).

**Repository visibility:** the project was prepared for GitHub and the workflows
run on the existing remote (`Anudeep-Reddy07/ContentMaker-Automation`), which is
**private**. The task asked for a *new public* repository; creating or changing
visibility was not performed. Everything needed is committed and pushed, so
making it public is a repository setting, but "public repository" itself is
**NOT DONE**.

## 7. Tests and checks

| Check | Result |
|---|---|
| `uv run pytest` | **186 passed** (146 preserved + 40 new) |
| `uv run ruff check .` | pass |
| `uv run ruff format --check .` | pass |
| `uv lock --check` | pass |
| `scripts.setup_models --verify` | pass (3 files, hashes match) |
| GitHub `ci` workflow | success |

New tests cover: provenance classification and routing, segment command/container
mapping, Wikimedia video query + Ogg MIME, Archive.org mediatype scoping and
runtime, 429 download retry, Ogg sniffing, long-video pipeline fallback,
benchmark metrics and contact sheets.

## 8. Acceptance table

| Requirement | Status | Evidence |
|---|---|---|
| All 15 topics benchmarked, difficult topics kept | **PASS** | §1, 0 failures |
| Held-out topics added and evaluated | **PASS** | §3, 6 topics |
| Contact sheets with accepted + rejected | **PASS** | 15 sheets in benchmark dir |
| Precision/coverage/subject accuracy from real labels | **PASS** (main) / **PARTIAL** (held-out 0.862) | §1, §3 |
| Thresholds unchanged | **PASS** | `config/scoring.yaml` untouched |
| Provenance gate, four-way classification | **PASS** | §2 |
| 1518 false positives removed without hardcoding | **PASS** | 2 → 0 FPs; precision 0.50 → 1.00 |
| No second large model added | **PASS** | CLIP only |
| Video retrieved, downloaded, analysed, accepted | **PASS** | §4, 3 local + 1 on Actions |
| Video provider contribution / volume / time reported | **PASS** | §4 |
| Long-video bounded segment extraction | **PARTIAL / NOT TESTED live** | implemented + tested; live segments hit CDN 429 |
| Automatic webpage discovery exercised | **PASS** | §5, robots-aware HTML + Playwright |
| ≥3 approved non-stock sites with working adapters | **PASS** (API adapters) | Cleveland, SMK, Internet Archive |
| No restriction bypass / unverifiable licences | **PASS** | robots and licence gates refused |
| API-only vs scraping comparison | **PASS** | §5, 14 vs 13 accepted |
| CI + Phase 1 workflows on GitHub runners | **PASS** | §6 |
| Cold/warm time, RAM, disk, model, inference, artifact | **PASS** | §6 |
| Run without optional API keys | **PASS** | §6, providers skipped |
| CPU-only, no external inference API | **PASS** | asserted in workflow |
| New public repository | **NOT DONE** | existing remote is private; visibility unchanged |
| 146 existing tests preserved, new tests added | **PASS** | §7, 186 total |
| Lint, format, dependency and model verification | **PASS** | §7 |
| Phase 2 not started | **PASS** | no Phase 2 code |

## 9. Remaining limitations

1. **Held-out precision 0.862** — illustration/specimen false positives on
   ordinary animal topics (narwhals). The provenance gate only covers historical
   identity; extending it to "is this a photo of the living animal" needs a
   separate check, which was out of scope.
2. **Video supply is thin.** Only 3 accepted videos across 6 topics; Commons,
   Openverse (no video API) and Archive.org rarely expose reusable video with
   verifiable per-asset licences. NASA video is deliberately unverified by policy.
3. **Long-video segment acceptance is unproven live** because of CDN rate
   limiting during the local run; it is tested at unit/integration level and
   should be re-checked from a different network.
4. **Stylised historical artworks** that are genuinely relevant (e.g. an Eiffel
   Tower print) fail the photo-calibrated semantic gate. Lowering thresholds was
   explicitly avoided.
5. **One reviewer, small samples** (67 main / 29 held-out / 3 video accepted
   assets); no inter-annotator agreement.
6. **Museum APIs add candidates but no accepted assets** in these topics; their
   value is unproven beyond licence-safe discovery.
7. **GitHub repository is private**, not the requested new public repository.
