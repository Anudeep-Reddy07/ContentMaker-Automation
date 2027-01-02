"""Production-wide source identity and assignment of scarce views to spoken beats."""

import math
from collections import Counter
from functools import lru_cache

import cv2
import numpy as np

from topics.visual_roles import ILLUSTRATIONS

FPS = 30


def fingerprint(gray):
    """DCT pattern in native and reflected orientation, independent of resolution."""

    def sign(im):
        coeff = cv2.dct(cv2.resize(im, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[
            :8, :8
        ]
        return int.from_bytes(np.packbits(coeff > np.median(coeff)).tobytes(), "big")

    return sign(gray), sign(cv2.flip(gray, 1))


def alike(left, right, limit=6):
    return min((left[0] ^ trial).bit_count() for trial in right) <= limit


def same_print(a, b):
    """Validate local keypoint matches geometrically to recognize two scans or crops."""
    if alike(fingerprint(a), fingerprint(b)):
        return True
    detector = cv2.ORB_create(nfeatures=750, fastThreshold=10)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def features(im):
        scale = 600 / max(im.shape)
        points, data = detector.detectAndCompute(cv2.resize(im, None, fx=scale, fy=scale), None)
        return np.float32([p.pt for p in points]), data

    xy, left = features(a)
    if len(xy) < 18:
        return False
    for view in (b, cv2.flip(b, 1)):
        uv, right = features(view)
        if len(uv) < 18:
            continue
        pairs = [m for m, n in matcher.knnMatch(left, right, k=2) if m.distance < 0.74 * n.distance]
        if len(pairs) < 16:
            continue
        start = xy[[m.queryIdx for m in pairs]]
        end = uv[[m.trainIdx for m in pairs]]
        _, mask = cv2.estimateAffinePartial2D(start, end, ransacReprojThreshold=4)
        if mask is None or mask.sum() < max(14, 0.62 * len(pairs)):
            continue
        # A shared watermark, stamp or small subject detail is insufficient.
        if all(np.ptp(pts[mask.ravel() > 0], axis=0).min() > 45 for pts in (start, end)):
            return True
    return False


def identities(paths, media, scans):
    """Cross-provider matches share a single repetition budget."""
    aliases = {}
    seen = {}
    prints = {}
    frames = {}
    for k, path in paths.items():
        item = media[k]
        checks = [item.get("content_sha256"), item.get("media_url")]
        alias = next((seen[x] for x in checks if x and x in seen), None)
        if alias is None and item["media_type"] == "image":
            view = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
            if view is None:
                raise ValueError("unreadable identity frame")
            alias = next(
                (other for other, prior in prints.items() if same_print(view, prior)), None
            )
            if not alias:
                prints[k] = view
        if alias is None and k in scans:
            samples = scans[k].hashes
            if samples:
                probes = samples[:: max(1, len(samples) // 12)]
                alias = next(
                    (
                        other
                        for other, prior in frames.items()
                        if sum(any(alike(pair, f) for f in prior) for pair in probes)
                        >= max(3, math.ceil(0.6 * len(probes)))
                    ),
                    None,
                )
                if not alias:
                    frames[k] = samples
        aliases[k] = alias or k
        for x in checks:
            if x:
                seen[x] = aliases[k]
    return aliases


def windows(audio):
    """Use approved scene boundaries, then snap interior cuts to a word or phrase."""

    def frame(t):
        return math.ceil(t * FPS - 1e-8)

    marks = {frame(w["start"]): 5 for w in audio.get("words", [])}
    marks.update({frame(g["start"]): 0 for g in audio.get("subtitles", [])})
    total = frame(audio["duration"])
    start = 0
    for scene in audio["scenes"]:
        end = frame(scene["end"])
        if end < total and (end - start < 42 or total - end < 42):
            continue
        frames = end - start
        # A single complete 3.7s thought rarely benefits from two near-identical
        # archive shots. Preserve its boundary without lengthening the speech.
        n = 1 if frames <= 116 else max(round(frames / 85), math.ceil(frames / 110))
        for j in range(n, 0, -1):
            if j == 1:
                yield start, end
                start = end
            else:
                ideal = start + round((end - start) / j)
                low = max(start + 43, end - 110 * (j - 1), ideal - 10)
                high = min(start + 110, end - 43 * (j - 1), ideal + 10)
                options = [
                    (abs(ideal - v) + cost, v) for v, cost in marks.items() if low <= v <= high
                ]
                cut = min(options, default=(0, ideal))[1]
                yield start, cut
                start = cut


def archive_spacing(grid):
    """Let a photograph bridge two lines when both allow the very same stills.

    A succession of four-second thoughts should not force two cuts per
    thought. Do not move the boundaries of any live or restricted footage.
    """

    def palette(row):
        if any(opt["moving"] for _, _, opt in row[3]):
            return None
        return frozenset(k for _, k, _ in row[3])

    i = 0
    while i < len(grid):
        pool = palette(grid[i])
        j = i + 1
        while pool and j < len(grid) and palette(grid[j]) == pool:
            j += 1
        group = grid[i:j]
        i = j
        first, last = group[0][0], group[-1][1]
        count = math.ceil((last - first) / (3.6 * FPS))
        if count >= len(group) or len(group) < len(pool):
            yield from group
            continue
        left = first
        for n in range(1, count + 1):
            right = first + round(n * (last - first) / count)
            overlap = [row for row in group if row[0] < right and row[1] > left]
            scenes = {
                s["scene_id"]: s
                for row in overlap
                for s in row[2]
                if math.ceil(s["start"] * FPS - 1e-8) < right
                and math.ceil(s["end"] * FPS - 1e-8) > left
            }
            strongest = max(overlap, key=lambda row: min(right, row[1]) - max(left, row[0]))
            yield left, right, list(scenes.values()), strongest[3]
            left = right


def choose(grid, media, scans, aliases, best, history):
    """Bounded sequence search. Prefer distinct sources and keep useful archive views for reveals."""

    @lru_cache(maxsize=1024)
    def extra(key, frames, interval):
        return best(scans[key], frames / FPS, [interval])

    # An earlier choice of an all-purpose portrait can exhaust the only safe
    # views of an outcome. Keep scarce choices available until their beat.
    scarcity = Counter()
    future = []
    for _, _, _, options in reversed(grid):
        future.append(scarcity.copy())
        available = {aliases[k] for _, k, _ in options}
        for key in available:
            scarcity[key] += 1 / len(available)
    future.reverse()
    # score, ordered selections, repetition count for photographs
    states = [(0.0, [], 0)]
    for n, (start, end, scenes, options) in enumerate(grid):
        next_states = []
        for prior, seq, returns in states:
            for score, key, info in options:
                repeated = [i for i, s in enumerate(seq) if s["identity"] == aliases[key]]
                if len(repeated) > 1 or (repeated and repeated[-1] == n - 1):
                    continue
                gain = score
                item = media[key]
                use = item["visual_use"]
                moving = info["moving"]
                reason = ""
                if repeated:
                    last = seq[repeated[-1]]
                    if last["media_id"] != key:
                        continue
                    if moving:
                        prior_start = last["local_start"]
                        other = extra(
                            key, end - start, (prior_start, prior_start + last["duration"])
                        )
                        if not other:
                            continue
                        _, take = other
                        # A second take must look different even if its times differ.
                        scan = scans[key]

                        def center(t, d, scan=scan, hz=take["sample_hz"]):
                            return scan.hashes[
                                min(
                                    len(scan.hashes) - 1,
                                    max(0, round((t - scan.start + d / 2) * hz)),
                                )
                            ]

                        if scan.hashes and alike(
                            center(take["local_start"], (end - start) / FPS),
                            center(prior_start, last["duration"]),
                            9,
                        ):
                            continue
                        info = dict(take, layout="cover")
                        gain -= 0.54
                        reason = "Distinct moving interval supporting the same action or subject."
                    else:
                        if (
                            returns >= 2
                            or n - repeated[0] < 5
                            or not (
                                info.get("matched_detail")
                                or use["role"] in {"archive", "explanatory"}
                                or n == len(grid) - 1
                            )
                        ):
                            continue
                        gain -= 2.6
                        reason = (
                            "Return to the established subject for the resolution."
                            if n == len(grid) - 1
                            else "Revisit the identified subject or archive on a later matching beat."
                        )
                if moving:
                    gain += 0.55 if history else 0.65
                    if use["role"] == "direct":
                        gain += 0.25
                if use["role"] == "environment":
                    gain -= 0.12
                    if seq and seq[-1]["relationship"] == "environment":
                        gain -= 0.38
                if seq and use["role"] in ILLUSTRATIONS and seq[-1]["concept"] == use["concept"]:
                    gain -= 0.6
                if n == 0 and info.get("subject_named"):
                    gain += 0.42
                transition = "cut"
                if not moving and n and n % 2 == 0:
                    transition = "crossfade"
                elif n >= 4 and n % 5 == 0:
                    transition = "directional" if moving else "zoom"
                shot = dict(
                    **dict(info, subject_named=info.get("subject_named", False)),
                    media_id=key,
                    identity=aliases[key],
                    kind=item["media_type"],
                    start_frame=start,
                    end_frame=end,
                    duration=(end - start) / FPS,
                    source_start=(item.get("analysis_window_start_s") or 0) + info["local_start"],
                    scene_ids=[s["scene_id"] for s in scenes],
                    claim_ids=list(dict.fromkeys(cid for s in scenes for cid in s["claim_ids"])),
                    depiction="contextual",
                    relationship=use["role"],
                    concept=use["concept"],
                    illustrative_label=use["label"],
                    reuse_reason=reason,
                    transition=transition,
                    transition_frames=0 if transition == "cut" else 5,
                )
                if not moving:
                    motions = ("push_in", "track", "pull_out", "diagonal", "reveal", "emphasis")
                    index = sum(not s["moving"] for s in seq)
                    shot["effect"] = (
                        motions[index % len(motions)] if info["layout"] == "cover" else "hold"
                    )
                next_states.append(
                    (prior + gain, [*seq, shot], returns + int(bool(repeated) and not moving))
                )
        if not next_states:
            raise ValueError(f"no diverse, truthful shot assignment at frame {start}")
        # Avoid spending every branch on a different order of the same assets.
        states = []
        used = set()

        def reserve(row, demand=future[n]):
            return row[0] - sum(demand[s["identity"]] for s in row[1])

        for row in sorted(next_states, key=reserve, reverse=True):
            signature = (tuple(sorted(s["media_id"] for s in row[1])), row[1][-1]["media_id"])
            if signature not in used:
                used.add(signature)
                states.append(row)
                if len(states) >= 64:
                    break
    return states[0][1]


def audit(shots, media, count, decoded=None):
    """Measure on the encoded frame clock. Animated stills never count as footage."""
    totals = Counter()
    visits = Counter()
    photos = Counter()
    intervals = {}
    moving = 0
    repeats = []
    for i, s in enumerate(shots):
        k = s["media_id"]
        asset = media[k]
        use = asset["visual_use"]
        key = s["identity"]
        length = s["end_frame"] - s["start_frame"]
        if (
            use["role"] != s["relationship"]
            or use["label"] != s["illustrative_label"]
            or use["concept"] != s["concept"]
        ):
            raise ValueError("changed illustrative purpose or label")
        if i and shots[i - 1]["identity"] == key:
            raise ValueError("consecutive source reuse")
        visits[key] += 1
        if visits[key] > 1:
            if visits[key] > 2 or not s.get("reuse_reason"):
                raise ValueError("unexplained or excessive asset repetition")
            repeats.append(dict(source=k, shot=i + 1, reason=s["reuse_reason"]))
        if asset["media_type"] == "image":
            if s["moving"]:
                raise ValueError("animated still counted as footage")
            photos[key] += 1
        else:
            lo = s["source_start"]
            hi = lo + length / FPS
            if any(a < hi - 1e-6 and b > lo + 1e-6 for a, b in intervals.setdefault(key, [])):
                raise ValueError("repeated source interval")
            # This report is compared after the package has crossed a JSON
            # boundary. Keep the time pairs JSON-native on both sides.
            intervals[key].append([lo, hi])
            if not s["moving"] or s.get("active_fraction", 0) < 0.36:
                raise ValueError("unverified source motion")
            moving += length
        totals[use["role"]] += length
    if sum(totals.values()) != count or sum(v - 1 for v in photos.values()) > 2:
        raise ValueError("incomplete coverage or excessive repeated photographs")
    if decoded is not None and [
        (s["start_frame"], s["end_frame"], s["media_id"]) for s in decoded
    ] != [(s["start_frame"], s["end_frame"], s["media_id"]) for s in shots]:
        raise ValueError("decoded edit does not match source intervals")
    return dict(
        shots=len(shots),
        unique_assets=len(visits),
        unique_photos=len(photos),
        unique_clips=len(intervals),
        max_photo_reuse=max(photos.values(), default=0),
        genuine_frames=moving,
        footage_pct=round(100 * moving / count, 1),
        role_frames=dict(totals),
        role_pct={k: round(100 * v / count, 1) for k, v in totals.items()},
        reuses=repeats,
        source_intervals=intervals,
        measured_frames=count,
    )
