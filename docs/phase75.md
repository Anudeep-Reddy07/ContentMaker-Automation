# Vertical production and review

Use **ContentMaker production** on main. The default mode, `generate_and_validate`, creates a new Short and verifies the YouTube channel by preparing a simulated private request. It cannot upload. Leave choices and approval empty. Choose a supported category such as Animals or leave all. Use `generate_only` to omit YouTube authentication. Existing publishing modes keep their separate approval requirements.

**Resume** takes a previous production run ID and continues with its original research and cumulative model usage. It needs the matching artifact. Use the most recent failed run in the chain. A failed run can contain earlier files, so check the workflow conclusion, publisher simulation, current state and release seal before using them.

**Upgrade review** takes one previously unmodified legacy review or a deferred checkpoint with revised evidence. It validates the package against restored state and archives the historical payload. It then restages the story using the approved evidence and media. No prior release decision transfers. The previous run's usage is retained separately in av_revision.json. The allowance is 12 calls and 35,000 charged or reserved tokens for an unpublished review, or nine calls and 24,500 for a deferred correction. Use resume after starting a revision. Re-importing an old review is blocked. These are internal limits independent of provider quotas.

## Reading the artifact

Download production-RUN_ID, extract it and open release/report.html. The release directory includes short.mp4, the cover candidates, thumbnail-preview.jpg, the title and description in youtube_metadata.json, a contact sheet, clean narration, voice samples, the mixed WAV and the isolated soundtrack. The shots.jpg rows show the first clear frame, midpoint and last frame of each shot. The selected_frames directory also includes transition starts. The smaller motion_preview.mp4 is for quick viewing. Always evaluate the full resolution short.mp4 before approving.

- **Story** is in phase3/story/TOPIC_ID. Check the source excerpts, claim IDs, hook, ending and review decisions. The original script is part of the sealed audio input.
- **Voice** is in phase4/TOPIC_ID. See [audio and music](audio-production.md). Cues never become spoken markup. Alignment is computed before mixing.
- **Edit** is in video/TOPIC_ID. The shot plan is frame-based and may span narration segments. Footage is sampled in the approved window before graphic overlays. Coherent camera motion and independently moving details can both qualify. A pan on a photograph never counts. Coordinates are normalized source positions. Source times include the original extraction offset. Source audio is disabled.
- **Validation** compares the encoded MP4 with the compositor, checks the scheduled highlight locations, tracks texture on decoded upper-frame samples outside transitions and captions, and separately checks decoded music and narration. Low-motion warnings are diagnostic. Check whether important subjects stay visible and whether a contextual shot could be misunderstood. A machine pass cannot record a human listening or viewing decision.
- **Rights** remain in publishing_package.json and description.txt. The renderer uses installed fonts and stores no font or voice packs in the artifact. Do not strip the credits from the description.

## Reproducing a comparison

Run `uv run python -m scripts.av_review LEGACY_PRODUCTION_DIRECTORY REVIEW_DIRECTORY` on an extracted pre-upgrade production. The result includes the estimated base foreground area from the old compositing geometry and optical tracking on actual decoded frames. For the new edit inspect release/quality.json and release/video_footage_report.json. The cover fraction is the time proportion of full-frame layouts. The old area ratio and the new duration proportion are different measurements. Inspect the frames themselves for edges, labels and the visible subject. Detecting accented pixels does not certify the underlying acoustic alignment.
