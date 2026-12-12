# Phase 3 implementation and live validation

Phase 3 produces scripts, provisional scenes, subtitle intent and a production handoff. It does not produce audio, aligned subtitles, rendered video or publication. The Enceladus path is operational; the second-category validation is recorded below when complete. Editorial polish remains a limitation of the minimal single-fact example.

## Phase 2 completion

Pending metrics/reporting fixes were tested and pushed in `0ace68a`: richer stage counts, research-attempt accounting independent of duplicate assessed subjects, and an adaptive-policy failure message replacing the obsolete two-source message. The completed [six-case diagnostic run 48762612125](https://github.com/Anudeep-Reddy07/ContentMaker-Automation/actions/runs/48762612125) was downloaded and inspected, without rerunning it:

| Subject | Actual outcome |
|---|---|
| Gutenberg / printing press | Not verified: quantitative/record claims lacked required corroboration |
| Eleusinian Mysteries | Verified ordinary claims; superlative excluded |
| Enceladus | Deferred: Groq HTTP 429 |
| Firefly | Deferred: Groq HTTP 429 |
| Socotra | Not verified: quantitative claims failed adaptive risk gates |
| Platypus | Verified ordinary claims |

That workflow used 24 attempts and 20,199 tokens. Its infrastructure success did not mean all six subjects verified. Full case metadata is in `phase2-research-cases.json`.

A reusable Phase 2 validator now checks schema, topic identity, approved claims, source/excerpt records, causal support, at least three perceptually distinct accepted assets, licenses, attribution, checksums, safe paths and claim mappings. It accepts the real schema-v2 Enceladus package and compatible schema-v1 manifests. Shared accepted-asset deduplication moved into `topics/assets.py` so validation does not import the expensive Phase 1 pipeline.

## Implementation and state

New modules: `topics/package.py`, `topics/assets.py`, `storytelling/{models,content,timing,grounding,planning,pipeline}.py`, `scripts/run_phase3.py`, `.github/workflows/phase3-test.yml`, focused tests and documentation. Modified `topics/media.py` to import the unchanged shared deduplication function, and `topics/evidence.py` to split citation-delimited sentences and guard unsupported causal additions. Phase 1 retrieval/scoring was not rewritten. No dependency was added; Python 3.12 and the existing uv lock are retained.

The pipeline validates input, verifies/restores media, attempts bounded enrichment from archived evidence, assigns stable C/M IDs, generates ranked hooks and narration, plans visuals, audits claim support and narration independently, computes deterministic timing/subtitle coverage, performs bounded corrections and writes a validated production package plus HTML. Unsupported candidate hooks can be rejected without discarding supported alternatives; switching to an alternative requires a fresh narration review. Numerical values must appear in approved claim text, not merely in the broader evidence excerpt. Causal additions need explicit evidence and entailment review.

The typed production schema is version 1. Phase 2 schema is unchanged. Existing `production_status` JSON holds checkpoints and script_generating/script_deferred/script_ready; no DB migration was necessary. Topic/publication states are untouched. A thirty-minute lease and the shared `phase2-persistent-state` workflow concurrency group protect processing. Successful stages survive normal failures and are reused across fresh runners; completed scripts require explicit force to regenerate. Large media stay in artifacts, not Git/state.

## Inspected Enceladus output

Input: actual [Phase 2 run 48759750638](https://github.com/Anudeep-Reddy07/ContentMaker-Automation/actions/runs/48759750638), topic `30e94af4f02c42d2937005ac`, six accepted licensed images. No replacement input or script was manually fabricated.

Accepted Phase 3 run: [48932306910](https://github.com/Anudeep-Reddy07/ContentMaker-Automation/actions/runs/48932306910), implementation `d344f96242692d8088aa117798fb6f1a506d025a`. CI [48932094936](https://github.com/Anudeep-Reddy07/ContentMaker-Automation/actions/runs/48932094936) passed.

Angle: **Enceladus as the main source of Saturn’s E ring**.
Selected hook: **Enceladus feeds Saturn’s E ring.**
Complete generated narration:

> Enceladus feeds Saturn’s E ring. Enceladus orbits inside the ring’s densest region. It supplies the ring’s material composition.

All three segments map to C1, original claim `8b1c389df9b839d1033ba7ca`: Enceladus orbits in the densest part of the E ring and is its main material source. The source is the actually retrieved [Wikipedia Enceladus article](https://en.wikipedia.org/wiki/Enceladus). Its exact excerpt remains in the production package. References were not independently retrieved. There is no narrated plume mechanism, mass-ejection rate or life claim.

The attempted enrichment did not leave usable additions in the resumed checkpoint. Quantitative and unsupported causal proposals were excluded. The final plan is **9.844 seconds**, below the preferred 15–25-second compact range rather than padded to reach it. It contains **3 scenes**, **5 subtitle groups**, and a **0.655 editorial score** (heuristic, not a performance prediction). Its wording is basic and partly repetitive; this is a functional compact factual handoff, not evidence of consistently excellent storytelling.

| Scene | Timing | Asset | Treatment / license |
|---|---|---|---|
| SC1 | 0–2.877s | M1: Enceladus — July 15 2005 | Contain, push-in; Kevin M. Gill / CC BY 2.0 |
| SC2 | 2.877–6.529s | M2: Enceladus Mosaic | Contain; NASA/JPL/Space Science Institute / US government public domain |
| SC3 | 6.529–9.844s | M3: Enceladus — nIR+UV — October 28 2015 | Contain, horizontal pan; Kevin M. Gill / CC BY 2.0 |

All imagery is explicitly contextual. None is described as footage of ring formation. The full six-asset manifest, download references and checksums are preserved. I revalidated all file hashes, claims, timeline and caption token coverage, rendered the actual HTML in headless Chrome, and inspected the screenshot. Framing preserves the subject; attribution and subtitle emphasis are visible.

Artifact paths within the downloaded run:

- `30e94af4f02c42d2937005ac/production_package.json`
- `30e94af4f02c42d2937005ac/report.html`
- Local download: `outputs/actions-48932306910/phase3-48932306910-1/48932306910-1/`
- Inspected browser screenshot: `outputs/enceladus-storyboard.png`

The successful resume used **1 new request / 2,612 tokens**, **1.91s pipeline runtime**, **37s Actions job runtime**, and **96.71 MiB peak pipeline-process RSS**. It reused earlier completed stages; those numbers must not be mistaken for the cost of generating the whole example from scratch.

## Development failures and total usage

The first two green workflows were rejected during artifact inspection. They are not approved handoffs. The current validator rejects both outputs.

| Run | Inspection/outcome | Attempts | Reported tokens |
|---|---|---:|---:|
| 48847376303 | Rejected: narrated quantity leaked from excerpt beyond approved claim; misleading visual purpose | 8 | 11,940 |
| 48848584665 | Rejected: unsupported causal enrichment remained among approved facts | 8 | 13,151 |
| 48931113118 | Deferred after gates rejected bad facts; saved correction hit HTTP 429 | 11 | 16,253 |
| 48931638599 | Deferred: selected “how” hook promised an unsupported mechanism | 7 | 13,684 |
| 48932306910 | Accepted compact handoff after supported-hook selection and fresh review | 1 | 2,612 |

Total Enceladus Phase 3 development/validation usage: **35 completion attempts / 57,640 reported tokens**, including failed attempts. Model availability checks are logged separately. The accessible model was `openai/gpt-oss-20b`; no paid fallback was used. Each workflow stayed within its configured 12-attempt / 25,000-token budget. Resuming after a rate limit was a separate manual run, not an undocumented per-run budget increase.

## Second category and final checks

One bounded automatic Phase 2 selection was dispatched: [48932553128](https://github.com/Anudeep-Reddy07/ContentMaker-Automation/actions/runs/48932553128), Animals/Nature, 12 candidates, one selection, research 6, media 2, request budget 25, token budget 45,000, no manual topic. Result collection and subsequent Phase 3 validation are pending at this checkpoint.

Full suite on the implementation: **264 tests passed**, preserving all prior Phase 1/2 tests. Ruff lint/format and dependency-lock checks passed. Regression coverage includes package compatibility, fabricated excerpts, unknown IDs, quantity preservation, causal additions, subtitle/timeline integrity, changed checksums, safe paths, valid hook alternatives, compact duration, static plans, duplicate-ready prevention and checkpoint restoration across a durable-state round trip.

Final persistent-state inspection and the second-category result will be added before final delivery. See [phase3.md](phase3.md) for usage and the deferred optimization backlog. No Phase 4 work was started.

### Second-category inspection and delivery status

The Animals selection succeeded. “Did Dinosaurs Pull Back to Feed?” contained four images. One depicted an ancient beaver and lacked a license URL. Commit `0bdcbed` excludes assets missing license references and validates the remaining set. Three licensed dinosaur images remained. CI passed in run 48983704666.

Run 48983703927 deferred at factual review after HTTP 429, seven attempts and 11,122 tokens. The [checkpoint resume](https://github.com/Anudeep-Reddy07/ContentMaker-Automation/actions/runs/48983870692) generated a 12.106-second plan with two scenes, six subtitle groups and editorial score 0.685. It used one new request and 4,258 tokens in 3.71 seconds with 92.10 MiB peak process RSS. Persistent state recorded script_ready.

Generated narration: “Did dinosaurs pull teeth backward to eat? Bite marks show grooves, and birds and Komodo dragons use the same pull‑back technique, making cutting efficient.”

Manual inspection **does not approve this second narration for production**. The evidence says birds *of prey* use a *similar* technique. The narration broadens the subject to birds and strengthens “similar” to “same”. The efficiency claim has supporting evidence. Scene mappings were S1 → C1/C2 and S2 → C1/C2/C3. The mismatch between the stored ready status and this inspection is an outstanding factual-review defect. Treat this artifact as diagnostic.

PASS: pushed Phase 2 corrections, CI, prior tests, real package loading, bounded Groq integration, Enceladus grounding, duration, licensed contextual media, lossless subtitles, consistent timeline, HTML storyboard, real Actions execution, state round trip and no added paid dependency. FAIL: consistent qualifier preservation and production acceptance across both categories. Editorial polish remains limited. Actual post-TTS timing is outside this phase. Enceladus remained selected with script_ready recorded in durable state.
