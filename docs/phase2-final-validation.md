# Phase 2 live validation — 11 December 2026

The automatic end-to-end acceptance run passed and produced one inspected package with six licensed, distinct images. This establishes an operational Phase 2 path, not complete implementation of every requested enhancement. Phase 3 was not started. The remote approval allowance subsequently became available. Reporting corrections and the completed diagnostic results were committed and pushed as `0ace68a`.

## Actual runs and implementation

- Automatic validation: [48759750638](https://github.com/Anudeep-Reddy07/ContentMaker-Automation/actions/runs/48759750638), commit `61ae3954d61806d58bb6918f90be120f17b3e797`, **success**.
- CI for that commit: [48759750612](https://github.com/Anudeep-Reddy07/ContentMaker-Automation/actions/runs/48759750612), **success**.
- Earlier six-case diagnostics: [48759189080](https://github.com/Anudeep-Reddy07/ContentMaker-Automation/actions/runs/48759189080), commit `8544e72`; completed. Historical results precede strengthened quantitative-risk classification; the linked diagnostic JSON now records the corrected follow-up run.
- Corrected six-case diagnostics dispatched: [48762612125](https://github.com/Anudeep-Reddy07/ContentMaker-Automation/actions/runs/48762612125). Workflow succeeded; artifacts inspected. Eleusinian Mysteries and Platypus verified; Printing press and Socotra failed claim-risk gates; Enceladus and Firefly deferred on HTTP 429. Usage: 24 attempts / 20,199 tokens. Workflow success does not mean six verified subjects.

Automatic inputs were exactly: all categories, 16 candidates, 1 selected, research budget 6, media budget 3, Groq request budget 25, token budget 50,000, empty topic override.

## Confirmed causes and corrections

Previous logs/artifacts exposed robots redirect rejection, broad subjects retaining unsuitable discovery URLs, universal two-source rejection, invented or inaccurately transcribed excerpts, oversized Groq payloads, batch ID/schema failures, and excessive cooldown exclusion. The original 22 Wikipedia errors did not retain enough diagnostics to reconstruct every original HTTP status; subsequent access records now include endpoint/status/reason. Do not attribute all historical failures to the same status.

Corrections include adaptive source/risk policy, bounded robots redirects with URL validation and cross-origin checks, retry/circuit/TTL handling, resolved Wikipedia article discovery, article-body reference filtering, evidence-ID selection mapped to verbatim retrieved excerpts, bounded supported-claim narrative reformulation, short assessment IDs with per-entry recovery, bounded Groq accounting, configurable retry eligibility and exact-ID selected-topic protection. Existing Phase 1 retrieval and its license, visual relevance and perceptual deduplication gates remain in use.

Principal files: `topics/{policy,evidence,research,http,links,assessment,llm,store,models,config,pipeline,media}.py`; `scripts/{run_phase2,validate_research,phase2_state}.py`; `config/topics.yaml`; `.github/workflows/phase2-{test,research-validation}.yml`; focused unit/integration tests; migration and earlier Phase 2 infrastructure. Final local changes add reporting counts, ensure duplicate assessed subjects do not consume research attempts, and replace an outdated two-source failure message.

## Policy and providers

Adaptive default accepts ordinary facts from one suitable Tier 1 or Tier 2 document, with a retrieved exact excerpt and separate entailment check. Quantitative claims need precise evidence plus an authoritative primary source or independent corroboration. Extraordinary, disputed and recent claims require independent corroboration; high-risk claims require stronger authoritative evidence. Strict mode retains the two-source gate. Deterministic risk floors supplement LLM classification. Wikipedia is accepted only with references and without detected reliability warnings; its bibliography is not represented as independently verified.

The live run retrieved Wikipedia and an authoritative NASA article successfully. Wikipedia search/article links, configured RSS discovery and permitted institutional article retrieval are active paths. Europe PMC open-access retrieval exists and was previously exercised, but is not currently wired as a general production fallback; it must not be described as complete multi-provider research routing. Crossref, OpenAlex and Semantic Scholar were not added. No extra mandatory key or paid service was introduced.

## Measured automatic funnel

| Stage | Actual |
|---|---:|
| Discovered | 16 |
| Valid assessments | 10 |
| Assessment entries unresolved after recovery | 6 |
| Shortlisted / research attempted | 6 / 6 |
| Retrieved source documents | 7 |
| Claims extracted / supported | 12 / 4 |
| Research accepted | 2 |
| Accepted using one reliable source / multiple independent sources | 2 / 0 |
| Media preflight / full Phase 1 executions | 2 / 1 |
| Images analyzed / videos analyzed | 49 / 0 |
| Distinct accepted images / selected packages | 6 / 1 |

The second researched topic, gravitational lensing by Abell 2744, had three supported claims from NASA and passed preflight. It was deferred because the requested single selection was already filled. Other topics failed quantitative/entailment gates, source retrieval or the request budget. No unsupported claim was promoted to meet the selection target.

Groq model `openai/gpt-oss-20b` was verified accessible on the account. Usage: **25 requests**, **33,960 reported tokens**, **0 unknown-usage attempts**, **1 cache hit**; 11 requests returned rate limits and are included in the request total. No paid fallback. Pipeline runtime **493.59 seconds**; entire job **9m38s**; peak process RSS **1,680.11 MiB**. Phase 1 ran **172.83 seconds**, downloaded **22,092,523 bytes**, and used CPU CLIP inference. SMK timed out on four queries; other providers continued. Optional Pexels/Pixabay keys were absent and those providers were skipped.

## Package inspection

Selected ID: `30e94af4f02c42d2937005ac`.
Title: **Enceladus: The Hidden Engine of Saturn’s E Ring**.

The sole approved central claim says Enceladus orbits in the densest part of Saturn's E ring and is its main material source. Its excerpt was checked verbatim against the actual retrieved [Wikipedia Enceladus article](https://en.wikipedia.org/wiki/Enceladus) stored in research results. The package uses an ordinary Tier 2 single-source decision. Quantitative plume claims remain excluded.

This is usable for a brief factual segment; it does not independently establish every mechanism implied by the proposed “How does…” angle. Downstream work must use only `verified_claims`, not the unverified discovery description or excluded claims. Wikipedia's extracted `2003-04-10` publication date is not a validated date for this fact/current revision and should not be used as such.

All six downloaded assets match their SHA-256 manifests. Contact-sheet inspection confirmed distinct relevant views:

| Asset | Provider | License / credit |
|---|---|---|
| Enceladus — July 15 2005 | Openverse/Flickr | CC BY 2.0, Kevin M. Gill |
| Enceladus Mosaic | NASA | US government public domain, NASA/JPL/Space Science Institute |
| Enceladus — nIR+UV — October 28 2015 | Openverse/Flickr | CC BY 2.0, Kevin M. Gill |
| Surface of Enceladus | NASA | US government public domain, NASA/JPL |
| Europa and Enceladus comparison | Wikimedia | CC BY 2.0, Lunar and Planetary Institute |
| Enceladus — October 4 2007 | Openverse/Flickr | CC BY 2.0, Kevin M. Gill |

These are subject-context imagery, not verified footage of ring formation. The comparison image must retain its Europa/Enceladus labels. Scores range 0.9188–0.9445. The package includes durable source/download URLs, licenses, attribution, checksums and artifact-relative paths; actual media are in the workflow artifact, not Git. Artifacts expire after 14 days, so downstream retrieval must use the manifest when necessary. [Inspection record](phase2-live-inspection.json) contains exact asset URLs and checksums. The unmodified generated package and contact sheet are downloaded under `outputs/actions-48759750638/`.

## Tests and persistence

Full suite: **244 passed**, including the original Phase 1 tests. Ruff lint/format passed (99 files); `uv lock --check` passed. Focused reporting assertions cover supported counts, asset counts and explicit `NO_SELECTION`. A zero-package validation fails its acceptance step while state/artifacts are saved.

The live workflow restored existing history and logged `Persistent state saved; round-trip verified`. A subsequent read of `phase2-state/state.json` confirmed the selected Enceladus ID, normalized subject/title and selected state. Local tests also restore state across separate Git checkouts. State history was preserved; no media/cache/secrets were added to Git history.

## Acceptance and remaining limits

| Acceptance criterion | Result |
|---|---|
| Existing Phase 1 operational | PASS — real retrieval and preserved tests |
| All automated tests, lint, lock consistency | PASS locally |
| CI passes | PASS for pushed `61ae395` |
| Ordinary facts can use one reliable source | PASS — Wikipedia and NASA live cases |
| Unsupported claims rejected | PASS — negative tests and live excluded claims |
| Provider failures handled gracefully | PASS for tested failures; broader routing incomplete |
| Actual full media retrieval executes | PASS |
| Automatic topic passes factual/media gates | PASS |
| At least three licensed, distinct relevant assets | PASS — six inspected |
| Package inspected and usable for a supported short segment | PASS, limited to the one approved fact |
| Persistent state preserved | PASS |
| No paid dependency introduced | PASS |
| Corrected six-case diagnostic outcomes inspected | PASS — six outcomes inspected; two subjects verified |
| Every requested enhancement fully implemented | FAIL — limitations below |
| Final report/metrics committed and pushed | PASS — reporting corrections pushed in `0ace68a` |

Remaining work is explicit: category-aware research provider fallback remains incomplete; keyword relevance admitted an Axolotl disambiguation/fiction result into research (none was selected); article-specific reliability/primary-source classification needs more precision; assessment recovery still left six records unresolved; media-aware narrative adaptation and controlled downstream-abandonment recovery are not implemented. Resource bounds exist per stage/workflow, but no unified memory cap or comprehensive global network counter exists. Package serialization is structured but lacks a comprehensive final package validator. Publication-date inference for Wikipedia is imperfect. Phase 1 provider aggregate rejection counters can overlap across rounds, so they must not be interpreted as mutually exclusive unique candidates.

No further automatic benchmark campaign was run. The successful automatic run was followed only by the requested focused six-subject diagnostics. The earlier approval-review usage-limit blocker was resolved; diagnostic collection and the pending push are complete. See [phase2-research-cases.json](phase2-research-cases.json) for all six corrected case outcomes.
