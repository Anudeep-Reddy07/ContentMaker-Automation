# Scoring, gates and thresholds

Phase 1 separates **eligibility** (hard gates) from **ranking** (weighted scores).
A candidate that fails a gate is never ranked, and a high score can never
compensate for the wrong subject or an unusable license.

## Scale conventions

| Component | Range | How it is computed |
|---|---|---|
| `semantic_relevance` | 0..1 | linear min-max mapping of the best CLIP cosine similarity between the image and the topic prompts |
| `subject_accuracy` | 0..1 | `0.45 * scaled(subject_similarity) + 0.55 * margin_score` |
| `visual_quality` | 0..1 | `0.40*sharpness + 0.25*exposure + 0.20*contrast + 0.15*resolution` |
| `composition` | 0..1 | `0.55*centredness + 0.45*vertical_crop_retention` (9:16 crop) |
| `uniqueness` | 0..1 | 1.0 for kept representatives; 0 for duplicates that were dropped |
| `final_score` | 0..1 | weighted sum using `config/scoring.yaml` |

**CLIP cosine similarity is not a probability.** Raw values are stored next to the
normalized scores and shown in the report as "raw similarity". A cosine of 0.34
does not mean 34% confidence, and the mapping bounds are sample-derived.

### Semantic mapping

```
semantic_score = clip((cos - min) / (max - min), 0, 1)
```

`min` is the median topic similarity of labelled **confusable negatives**;
`max` is the 75th percentile of labelled **positives**. Bounds are produced by
`scripts/calibrate_thresholds.py` and recorded under `normalization.clip_similarity`
and `calibration` in `config/scoring.yaml`.

### Subject score

```
margin        = subject_similarity - max(negative_similarity over confusables)
s_margin      = clip(0.5 + margin / (2 * margin_scale), 0, 1)
subject_score = 0.45 * scaled(subject_similarity) + 0.55 * s_margin
```

A subject that is merely "roughly right" (a salamander for an axolotl, Jupiter for
Saturn) has a small or negative margin and therefore a low subject score, even if
its topic similarity is high.

## Gates (evaluated before ranking)

| Gate | Default | Effect |
|---|---|---|
| License verified | always | unverified/incompatible license → rejected |
| Media valid | always | corrupted, unsupported or too-small media → rejected |
| `semantic_relevance_min` | calibrated | rejecting media that only loosely matches the topic |
| `subject_min` | calibrated | rejecting confirmed subject mismatch |
| `subject_margin_min` | calibrated | confusable subject scores higher than the target → mismatch |
| `identity_sensitive_subject_min` | calibrated | stricter subject bar for species/named entities |
| `quality_min` | 0.20 | rejecting technically unusable media |
| video frame consistency | 0.4 pass ratio | a single good frame cannot carry a video |

Outcomes:

* **accepted** – every gate passed, identity confirmed when required
* **uncertain** – nothing disqualifying, but identity could not be confirmed on an
  identity-sensitive topic. Never presented as accepted.
* **rejected** – at least one gate failed, with the specific reason recorded

## Calibration

`scripts/calibrate_thresholds.py`:

1. scores labelled images with the same prompt construction used in production;
2. sets the linear mapping from labelled negatives/positives;
3. sets the semantic gate at the mapped 10th percentile of positives;
4. chooses the subject gate by maximising balanced accuracy (TPR − FPR), using the
   midpoint of the separable gap when classes are fully separated.

Calibration samples live in `tests/fixtures/calibration_manifest.yaml`
(33 images, 4 topics, positively-labelled subject vs a confusable negative). They
are **not** reused as the final evaluation set.

Current state: `calibration.status = calibrated`, 17 positives / 16 confusable
negatives, threshold values recorded in `config/scoring.yaml`.

## Video aggregation

Frame scores are aggregated with `0.5*mean + 0.3*p25 + 0.2*min` (configurable), so
a video with one strong frame and four irrelevant frames scores poorly. Subject
consistency across frames further penalises clips that change subject. Near-identical
frames are detected with perceptual hashes and excluded from aggregation.
