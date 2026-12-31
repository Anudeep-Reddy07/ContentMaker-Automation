# Complete short stories

## Run a production

On the main branch use [ContentMaker production](../.github/workflows/contentmaker.yml). Leave the mode at `generate_and_validate`. Choose `Animals`, `Nature`, `History` or `all` in the category field. This is a search constraint. No subject or script is required. The workflow authenticates the channel and simulates a private request. `generate_only` omits the channel check. A review archive grants no upload permission. The [publishing controls](phase7.md) still apply.

Unzip the production artifact and open `release/report.html` locally. Watch `release/short.mp4`, compare the three scored covers and check the evidence, pacing and captions. `publishing_package.json` identifies the winning cover and includes complete credits. YouTube thumbnail application requires a separate live test.

## How the length is earned

Discovery samples news feeds, topical searches and category articles. A lightweight editorial assessment and licensed media leads rank promising subjects. Only the leading candidate proceeds to full evidence extraction and media selection. The queue keeps alternatives available. History follows the sequence of an event or discovery. Other categories can follow a behavior, comparison, investigation or mystery.

Research uses distinct passages from across the article. Reference lists are excluded. The extractor maps connected observations to verbatim evidence. The independent verifier and adaptive risk policy still apply. A thin brief gets one focused expansion. Repeated word sets contribute little to the measure of usable detail. Remaining gaps defer that subject.

The draft combines the hook choices, title, teaser, structure, spoken beats and supporting claim IDs. The scene planner, voice delivery, tags, credits and caption groups use these records locally. A semantic review covers factual meaning, including implied causes, chronology and the final payoff. Revised lines return through the approval gate.

The planning target is usually 45–55 seconds. Word and letter counts, punctuation and prior voice timing inform the estimate. The real tests use the 48 kHz narration sample count and encoded stream durations. At 30 fps a rounded 1,800th frame would reach the excluded upper bound. An out-of-range master can trigger one measured correction to the middle of the story, preserving its hook and ending. Identical synthesis settings, cue text, pace, pause, voice and PCM checksums allow reuse. All word positions are measured against the final master. Earlier short review files retain historical evidence but cannot qualify as new productions.

## Checking a longer cut

Compare the setup, turning point and outcome with the linked source passages. In chronological accounts, the order of two accurate sentences can still be misleading. The editor distinguishes ongoing conditions from new events and checks whether an action described in the past perfect happened earlier. A wording correction always goes back through independent review. With unchanged evidence and structure, the reviewer can reuse sealed decisions on untouched lines while checking the complete revised sequence and the edited lines.

If a short sentence fails recognition in isolation, the aligner can include one or two following sentences from the same master. The retry supplies no transcript. Only timestamps inside the original sentence are eligible, and the usual coverage, numerical and timing checks still apply.

For a longer story, the shot planner spreads limited footage across the beats where the setting is actually supported. A later scene at another location cannot consume that allowance. The footage report counts moving source intervals separately from animated photos. On the three covers, compare the mobile preview with the full-size candidate. The score includes detail in the center of the preview so that a strong text match alone is less likely to select a featureless frame.

## Recovery and cost

For an interrupted run choose `resume` and enter the latest run ID in `prior_run`. The workflow restores the matching archive and persistent production records. The state branch contains compact evidence and decisions. It does not hold the MP4s. Keep the full archive before its retention period expires.

- `research/queue.json` contains the remaining ranked leads. `research/research_results.json` records the passages, decisions and any expansion.
- `phase3/story/usage_history.json` and `research/performance.json` retain the cumulative model attempts. `production_costs.json` summarizes provider, topic, operation and workflow totals. Candidate and workflow views overlap. Unknown reservations stay separate from reported use.
- `stage_history.json` includes unsuccessful stages and continues across resumes. Actions job time also includes installation, model retrieval, state synchronization and artifact transfer.
- `release/quality.json` and `video_footage_report.json` describe decoded frames and moving windows. Inspect the frames and listen separately. Machine checks cannot approve narration quality or entertainment value.

Normal production and recovery share a ceiling of 37 provider attempts and 75,000 charged or reserved tokens. Earlier phases keep their smaller budgets. If inspection detects a compound qualifier shortened into a different factual assertion in an unpublished review draft, one focused correction and independent review may use up to 6,000 additional tokens. This window permits at most three requests and 7,200 total tokens including any remaining headroom. It counts previous attempts across restarts and keeps the overall 37-request limit. The pipeline summary reports the separate window under `term_audit`. These are internal safety limits, independent of upstream free-tier quotas. No paid fallback or automatic public schedule is enabled.

For Groq's GPT-OSS 20B, the workflow can cache just the [upstream tokenizer](https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/tokenizer.json). Its size and SHA-256 are checked before use. The prompt and JSON schema are counted locally with a 25% margin, 512 extra tokens for template overhead and the full completion allowance, capped by the conservative byte estimate. Other models and unavailable vocabularies use the byte estimate. Each attempt records its initial reservation and method. Only provider-reported consumption or a confirmed pre-inference rejection can replace a reservation. Old unknown charges remain in the ledger.
