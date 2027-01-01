# Reviewing a directed Short

Launch [ContentMaker production](../.github/workflows/contentmaker.yml) on main with `generate_and_validate`. Use a category to guide automatic selection or leave it at `all`. This manual mode runs the production on one Ubuntu CPU runner. It performs a read-only check of the intended channel and simulates a private request. A completed review package conveys no publication authorization.

Open `release/report.html` offline after extraction. Watch the first sentence without looking at the title. Identify who is involved, what they want or what changed, and whether the ending answers that setup. Use `release/shots.jpg` to inspect the first clean frame, middle and end of each shot. Compare the three covers at phone size. Listen to `release/short.mp4` and use `release/narration.wav` to check pronunciation separately from the mix.

## What to inspect

| Question | Evidence |
| --- | --- |
| What is this story about? | `phase3/story/<topic>/editorial_plan.json` contains a short outline, the selected format, search concepts and reader findings. The spoken script and approved references take precedence over brainstorming. |
| Did a reader check the meaning? | `production_package.json` binds spoken lines to claims, source passages and individual decisions. The eight listening checks cover the subject, progression, terminology, setup, curiosity, resolution, connections and simplicity. They evaluate a transcript. No machine result substitutes for human listening. |
| Why did a clip appear? | `phase3/story/<topic>/media/director/index.json` records searches, provider errors, preview similarities, downloaded candidates, exclusions and selected source files. Preview scores rank candidates. Multiple decoded frames, identity rules, license and visible motion determine eligibility. |
| Was footage reused? | `release/video_footage_report.json` uses encoded frame counts. Check the role breakdown, unique sources, maximum photograph appearances, intervals and reasons for each return. Inspect individual shots for inaccurate visual implications. |
| Did this job cost more than the final attempt? | `production_costs.json` separates reported tokens from unmetered reservations. Workflow and topic totals describe the same attempts. Adding both double counts them. The previous cut of a historical revision appears separately. |
| Is release allowed? | The publishing manifest, authorization checks and private-request simulation remain separate from technical QC. `review_required` still needs human review. See [publication controls](phase7.md). |

## Visual relationships

The opening should establish identity. An archival image can be more useful here than a dramatic but unrelated modern video. Search terms for action, setting and equipment come from individual narrative beats. A clip can depict an approved action or setting without identifying the original event. Stock paired with a historical incident carries a short illustrative disclosure. The description retains the attribution and source links. The pipeline does not count camera movement on a still as footage.

Distinct-source checks use file and provider identity, image fingerprints, local image features, and sampled video frames. A new crop cannot reset the appearance count. The planner prefers a continuous new take, rejects overlapping reuse, and can defer a story without enough distinct eligible material. A second use of an archival photograph must have a recorded purpose. Inspect the reason and the image together.

## Provider audit

The configured [registry](../config/providers.yaml) determines which adapters can run. Only the source page and license for an individual asset can establish its eligibility.

| Provider | Role in this pipeline |
| --- | --- |
| [Pexels](https://help.pexels.com/hc/en-us/articles/360042295174-What-is-the-license-of-the-photos-and-videos-on-Pexels) | Images and footage, including illustrated actions and environments. Uses the existing optional key. Verify the creator and each source URL. |
| [Pixabay](https://pixabay.com/service/faq/) | Optional image and footage searches. If configured, the repository secret is `PIXABAY_API_KEY`. No other credential substitutes for it. |
| [Wikimedia Commons](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia) | Images and video with per-file license checks. Historical and species-specific passes can use authentic photographs without treating their search text as provenance. |
| [Internet Archive](https://archive.org/developers/) | Approved web adapter for initial image and video discovery. Requires acceptable item-level rights, format and provenance. |
| [NASA](https://www.nasa.gov/nasa-brand-center/images-and-media/) | The registry holds video reuse as unverified because third-party content may be present. Individual images remain subject to the existing checks. |
| [Openverse](https://openverse.org/), [Unsplash](https://help.unsplash.com/en/articles/2511245-unsplash-api-guidelines), [Cleveland](https://www.clevelandart.org/open-access), [SMK](https://www.smk.dk/en/article/smk-open/) | Image adapters. Preserve existing license filters, creator links and download tracking where required. |
| [NOAA Ocean Exploration](https://oceanexplorer.noaa.gov/expedition-ex2605-media-resources/) | Individual verified sources may be recovered. There is no blanket stock-video search. The historical diagnostic does not establish eligibility for other clips. |

No new key is required. Missing optional providers remain visible in diagnostics. API access alone does not grant commercial reuse, including for animated search results.

## Recovery

Use `resume` with the most recent production run ID after diagnosing a failure. Restore the artifact and state together. Never point the runner at an unrelated successful archive. An expired artifact may require verified asset recovery. The state branch contains no encoded movies.

The production budget counts outstanding provider reservations even after an interruption. If the provider rejects a strict [structured response](https://console.groq.com/docs/structured-outputs), the reader can switch once to JSON with local coverage and schema checks. An absent decision, invalid verdict, changed claim or unresolved material correction cannot confer approval. Preserve the failed artifact and compare the cumulative ledger before considering another attempt.
