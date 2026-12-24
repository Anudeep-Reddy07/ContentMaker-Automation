# Narration and music in the unified workflow

The normal production entry point invokes `scripts/run_phase4.py` on an approved script. It creates a 48 kHz mono narration stem and measures word boundaries with the pinned INT8 Faster-Whisper model. It never transcribes the music mix. The compressed preview and comparison voices stay outside the approval path.

## Listening comparison

Each Phase 4 output includes `voice_samples/manifest.json` and three WAVs of the same approved opening. Compare `baseline.wav` (af_heart, constant speed), `delivery.wav` (the selected production voice) and `alternate.wav` (normally am_michael). Check pronunciation, question intonation, pauses and a comfortable listening level. The samples are for side-by-side review. A passing acoustic check does not indicate listener approval.

The default af_kore came from a local CPU probe using the approved 53-word Greenland script from run 51344893907. The same three segments were synthesized for each voice at speeds 1.03, 0.96 and 0.90, then independently decoded with Faster-Whisper small.en. These probe speeds differ from the final adaptive settings.

| Kokoro voice | Recognized words in order | Speech time excluding segment pauses | Synthesis time on the local test machine |
|---|---:|---:|---:|
| af_heart | 53/53 | 21.03 s | 4.74 s |
| af_bella | 53/53 | 21.62 s | 4.86 s |
| am_michael | 53/53 | 23.57 s | 5.44 s |
| af_kore | 53/53 | 22.20 s | 6.34 s |

Among these takes, af_kore had the broadest observed pitch variation and produced no raw over-range samples. The probe used short-window waveform autocorrelation to compare fundamental-frequency variation. Octave errors are possible. This was a selection aid, not a naturalness score. Users can select another voice through the individual Phase 4 workflow.

The [Kokoro model card](https://huggingface.co/hexgrad/Kokoro-82M) labels the weights Apache 2.0 and describes commercial deployments. The [voice table](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md) identifies the preset voices and provides upstream training-data assessments. The pipeline downloads a [pinned ONNX conversion and voice pack](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) and verifies the model and voice hashes in Actions. We do not redistribute the pack in artifacts, claim separate voice-owner endorsements, or clone a person's voice. Review upstream terms again before changing voice sources.

[Gemini TTS](https://ai.google.dev/gemini-api/docs/speech-generation) supports expressive direction. Its [pricing page](https://ai.google.dev/gemini-api/docs/pricing) lists a free tier for Flash-Lite TTS, but project-specific remaining quota and suitability for continued unattended use were not independently verified. The production voice and all comparisons use local models only.

## Delivery

`delivery_plan.json` documents sentence cues, role, synthesis speed and pause duration. The synthesis calls receive spoken text and numeric speed only. Question punctuation, contrast breaks, a faster opening and a more deliberate ending guide delivery. No emotion control, pitch shifting or voice changes are applied. The checkpoint identity includes the delivery plan and model digests. Changing either requires synthesis again. A verified master can be reused after interrupted alignment.

## Music rights and arrangement

Four instrumental recordings and one short transition sound were generated for this project with OpenAI Sound. No external songs, third-party samples or prompt-to-voice output are used. The [OpenAI Terms of Use](https://openai.com/policies/terms-of-use/) assign output to the user as between the parties, subject to applicable law and any applicable account agreement. This is the basis for retaining compact copies in this private repository and using them in monetized synchronized edits and review copies. No guarantee of exclusivity, copyright registration or Content ID eligibility is implied. Review rights before public use. Preserve the informational credit in descriptions. The media files have no separate MIT or public-domain grant.

The runner reads assets/sound/library.json, verifies the selected file digest, decodes it locally and cuts to the approved duration. Source offsets, edited lengths and hashes of both original and bundled files are recorded. The files are local. Rendering needs no Sound access, credentials or network downloads. The original full WAVs and private continuation data stay outside version control. The selection uses category, subject and topic identity for reproducibility. For a longer Short the mixer crossfades the last second into a repeat. Optional accent_seconds accepts at most two subdued silk transitions, disabled by default.

When adding a recording, verify commercial synchronization, download, storage and attribution rights separately. Add its 48 kHz mono MP3 to assets/sound and register the excerpt and both SHA-256 hashes in library.json. Add the title only to applicable palettes. Third-party tracks require their own license records, credits and updated rights handling before inclusion.

The renderer opens only the approved voice master for speech. A 10 ms sidechain detector lowers the accompaniment for speech, anticipates onsets and recovers gently during pauses. The instrumental stem includes the resulting gain changes, any requested reveal cues, fades and peak limiting. The mixer targets a 19 dB difference in active-region RMS, around −15.3 LUFS integrated and a true peak below −1 dBTP.

## Reviewing the encoded mix

The video output contains `music.wav` (isolated accompaniment), `mix.wav` (pre-AAC master) and `music_manifest.json` (score, provenance, checksums, mix levels and settings). The MP4 includes exactly this mix encoded as AAC. The manifest is also referenced by the sealed video package. The renderer validates both stems, decodes AAC and compares its waveform against the pre-encode master. It subtracts the processed voice from the decoded signal and checks the residual against the music in approximately one-second windows. It also compares the isolated processed narration to the approved clean master, and measures integrated loudness and true peak on the encoded file using FFmpeg. These tests distinguish missing music and speech corruption from ordinary codec losses. They cannot determine whether a listener likes the music or voice.
