# Phase 2 live-run corrections

Baseline inspected: [Actions 48604664467](https://github.com/Anudeep-Reddy07/ContentMaker-Automation/actions/runs/48604664467), commit `5f86eda`. Downloaded workflow logs and all JSON artifacts before editing code. It reported 20 discovered topics, six shortlisted, four research records, four Groq completion requests / 20,604 tokens, zero selected and zero full media runs.

## Evidence from the failed selection run

- The 22 Wikipedia errors were logged only as `HTTPStatusError`. Neither their HTTP status nor response bodies survived, so a definitive historical cause cannot be reconstructed. Replaying the original category request locally returned HTTP 200 with both the original user agent and an identified research user agent. An empty category response is also possible: several configured category names do not exist as exact Wikipedia categories. The category-to-article-search fallback is retained.
- Research consumed six source slots on Smithsonian category pages, ScienceDaily news indexes and MIT navigation pages. Their publisher credibility was mistaken for topical usefulness. These pages could never independently support the proposed central claims.
- A batch ID mismatch discarded all four assessments in that batch. The remaining broad subjects and routine appointment news were poor short-form candidates.
- Two research failures were collapsed into “Groq unavailable or invalid structured response.” Their response details were not retained. Four research records therefore understated the six attempted topics.
- A deferred record could remain a duplicate indefinitely when the same subject was rediscovered under a different ID. Discovery itself must not be a permanent publication marker.

## Changes

`topics/http.py` serializes Wikipedia requests, uses a descriptive user agent, records actual endpoints/status/reasons, bounds transient retries, honors bounded Retry-After and stops repeated calls after access denial. It never rotates proxies or bypasses access restrictions. Independent RSS discovery remains available. Configurable evergreen article seeds provide discoverable subjects when Wikipedia is available.

`topics/assessment.py` assigns short temporary IDs, validates each assessment separately, preserves valid peers, and retries only missing/invalid/duplicate entries once. The mapping to persistent topic IDs is deterministic. The editorial rubric asks for one evidence-grounded curiosity angle under 60 seconds, a recognizable visual subject and a targeted research query; it rejects generic overviews, routine announcements and low-interest news. A configurable curiosity floor supplements short-form suitability.

`topics/links.py` removes navigation, menus, related-content blocks and social/subscription/category/tag pages, extracting references from prose and article bodies. Retrieved sources must pass a subject-relevance gate before consuming evidence slots. Ranked retrieval favors primary indexed papers and independent publishers.

The researcher adds bounded searches through the documented free [Europe PMC REST interface](https://europepmc.org/RestfulWebService). Only open-access indexed MED records, excluding preprints/retractions, can supply XML full text. The retrieved API document is itself the citation URL; original DOI, journal/publisher, authorship and date are retained. An index hit alone is never treated as evidence. Article text must actually be downloaded and checked. No paywall or robots bypass is used. Scientific index coverage is narrower than a general web search engine.

The factual gates remain: verbatim retrieved excerpts, exact retrieved URL membership, separate entailment review, two independent credible sources for every central claim, and explicit contrary evidence. Publisher/copy/syndication checks are preserved; common origin identifiers also collapse duplicate papers. Research has a wall-clock bound and preserves partial evidence and diagnostic records when Groq or retrieval fails.

The Groq client distinguishes credentials/model errors, HTTP errors, rate limits, timeouts, transport failures, malformed JSON, completion truncation and schema validation. Retries are bounded and charged against budgets. Every attempt records reported usage where available; unreported usage remains conservatively reserved and is explicitly counted as unknown. Rejected 429 requests are recorded as zero inference tokens. Truncated responses may retry with a bounded larger completion cap; schema retries receive field/type diagnostics without copying sensitive inputs.

Expired deferred/failed records no longer block aliases through either lexical or semantic checks. Previously discovered records age out after cooldown. Selected/published records still block reselection. No state history is deleted or replaced as part of these fixes.

Reports now include assessed/shortlisted/research-attempted/research-completed/research-verified/preflight/full-media/media-verified counts, individual assessment outcomes, per-source relevance and retrieval failures, Wikipedia HTTP diagnostics, provider availability and full Phase 1 acceptance results. The Phase 1 implementation and the minimum of three distinct licensed and visually accepted assets are unchanged.

## Validation

The final live results are recorded separately after downloading the validation artifacts. No Phase 3 functionality is included.

### Actual live outcomes

Run 48608369130 succeeded as a workflow (7m47s elapsed; pipeline 401.24s; peak RSS 929.96 MiB). It discovered six topics, assessed/shortlisted/researched three, and selected zero. Wikipedia had no HTTP errors. Primary papers replaced navigation pages, but Groq rejected the oversized research input with HTTP 413. Reported usage was 3,591 tokens; the original accounting conservatively reserved 46,676 unknown tokens for the rejected request. This prompted bounded evidence windows and zero-inference accounting for explicit HTTP 413 rejection.

The focused follow-up run 48716515279 completed in 1m15s (pipeline 8.50s; peak RSS 931.21 MiB). It used three requests and 3,317 reported tokens. All attempts failed assessment envelope validation because the model supplied an additional top-level `title`. The final correction ignores descriptive envelope metadata while preserving individual assessment validation, with a regression test. This last envelope correction has not had another live run.

Neither run produced verified claims or selected packages, and neither exercised actual full media retrieval. The requested package target is **NOT MET**. Media acceptance and package inspection remain live-validation blockers. No verification or media gate was relaxed. The next bounded validation should use the corrected envelope and reduced evidence payload; further repeated campaigns were not performed. Persistent state restore/save succeeded in both workflows.
