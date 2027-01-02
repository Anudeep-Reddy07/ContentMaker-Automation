"""Plan edits in absolute frames, measuring motion before any graphics or reframing."""

import math
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np
from PIL import Image, ImageOps

from scripts import diversity
from topics.assets import location_matches
from topics.visual_roles import historical

FPS = 30
SAMPLE_HZ = 4
MAX_SCAN = 30
TARGET_MOVING = 0.80


def _frame(seconds):
    return math.ceil(seconds * FPS - 1e-8)


def beats(audio):
    """Snap cuts to nearby speech or caption boundaries without tying shots to sentences."""
    total = _frame(audio["duration"])
    # Prefer a whole phrase when a caption boundary is within half a second
    # of the ideal beat. A cut inside a phrase can separate an action from its object.
    # At forty seconds and up, snapping every two-second caption to a cut
    # exhausts the available takes early. Keep the opening brisk, then allow
    # a word boundary when the next phrase is too early for the beat.
    long_story = audio["duration"] >= 40
    boundaries = {
        _frame(w["start"]): (10 if long_story else FPS // 2) for w in audio.get("words", [])
    }
    boundaries.update({_frame(g["start"]): 0 for g in audio.get("subtitles", [])})
    boundaries.update({_frame(s["start"]): -2 for s in audio["scenes"]})
    start = 0
    while total - start > (92 if not start else 108):
        desired = start + (54 if not start else (84 if long_story else 79))
        low, high = (
            start + (39 if not start else 48),
            min(total - 41, start + (64 if not start else 102)),
        )
        options = {n: abs(n - desired) + cost for n, cost in boundaries.items() if low <= n <= high}
        end = min(options, key=options.get) if options else max(low, min(desired, high))
        yield start, end
        start = end
    yield start, total


@lru_cache(maxsize=1)
def _faces():
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def _salient(rgb, gray, faces=True):
    """Estimate a focal point from faces or center-surround Lab color and detail."""
    h, w = gray.shape
    if faces and not _faces().empty():
        found = _faces().detectMultiScale(gray, 1.12, 7, minSize=(28, 28))
        if len(found):
            x, y, bw, bh = max(found, key=lambda f: f[2] * f[3])
            return (float((x + bw / 2) / w), float((y + bh / 2) / h))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    local = cv2.GaussianBlur(lab, (0, 0), 1.1)
    contrast = np.linalg.norm(local - cv2.GaussianBlur(local, (0, 0), min(h, w) * 0.09), axis=2)
    # The edge and corner priors deter watermarks, skylines and border decoration.
    yy, xx = np.mgrid[0:h, 0:w]
    x, y = (xx + 0.5) / w, (yy + 0.5) / h
    # Combine local edges and globally unusual luminance. A small saturated feature
    # on a muted background (e.g. an eye) deserves extra look room.
    luma = np.abs(local[:, :, 0] - local[:, :, 0].mean())
    saturation = np.linalg.norm(local[:, :, 1:] - 128, axis=2)
    rare = np.maximum(0, saturation - 3 * saturation.mean())
    attention = (1 + contrast**1.45 + 0.0005 * luma**3 + 0.025 * rare**3) * np.exp(
        -11 * ((x - 0.5) ** 2 + (y - 0.39) ** 2)
    )
    # Localized detail often marks the head rather than the center of a broad body.
    density = cv2.GaussianBlur(
        contrast**2 * np.exp(-9 * ((x - 0.5) ** 2 + (y - 0.38) ** 2)), (0, 0), w * 0.07
    )
    peak_y, peak_x = np.unravel_index(np.argmax(density), density.shape)
    center = np.array([np.average(x, weights=attention), np.average(y, weights=attention)])
    if density.max() > 1:
        center += 0.54 * np.clip(np.array([peak_x / w, peak_y / h]) - center, -0.19, 0.19)
    return tuple(map(float, center))


def screen_photo(asset):
    return asset.get("media_type") == "image" and bool(
        re.search(
            r"\b(?:smartphone|mobile phone|phone screen|tablet screen|mobile display)\b",
            asset.get("title") or "",
            re.I,
        )
    )


def screen_products(media, words):
    """Match named products in speech to actual screen captions, not search queries."""
    names = {
        t.casefold()
        for t in re.findall(r"\b[A-Za-z0-9]+\b", words)
        if len(t) >= 4 and re.search("[a-z][A-Z]", t)
    }
    return {
        key: names & visual_terms(asset["title"])
        for key, asset in media.items()
        if screen_photo(asset) and names & visual_terms(asset["title"])
    }


def still_focus(image: Image.Image, asset=None) -> tuple[float, float]:
    if screen_photo(asset or {}) and image.width > image.height:
        # A blurred book or bright hand may dominate coarse colour saliency.
        # Locate the portrait window that retains the greatest concentration
        # of in-focus detail, protecting the upper portion of the display.
        gray = image.convert("L")
        gray.thumbnail((960, 960), Image.Resampling.LANCZOS)
        w, h = gray.size
        edges = cv2.Laplacian(np.asarray(gray), cv2.CV_32F)
        detail = np.minimum(edges[round(h * 0.09) : round(h * 0.8)] ** 2, 900).mean(axis=0)
        energy = np.convolve(detail, np.ones(max(1, round(h * 9 / 16 / 1.16))), mode="same")
        if energy.max() > 1.45 * energy.mean():
            focus = np.average(np.arange(w), weights=(energy / energy.max()) ** 5) / w
            return float(focus), 0.36
    rgb = np.asarray(image.convert("RGB").resize(_size(*image.size), Image.Resampling.LANCZOS))
    return _salient(rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))


def _size(w, h):
    return max(1, round(288 * w / max(w, h))), max(1, round(288 * h / max(w, h)))


def _movement(before, after):
    """Sparse forward/backward flow. Remove consensus camera motion before tracking subjects."""
    h, w = before.shape
    delta = float(cv2.absdiff(before, after).mean())
    points = cv2.goodFeaturesToTrack(before, 160, 0.025, 5)
    if delta < 0.25 or points is None or len(points) < 4:
        return 0.0, 0.0, None, delta
    opts = dict(winSize=(15, 15), maxLevel=2)
    now, valid, error = cv2.calcOpticalFlowPyrLK(before, after, points, None, **opts)
    back, ok, _ = cv2.calcOpticalFlowPyrLK(after, before, now, None, **opts)
    keep = (
        (valid & ok).ravel().astype(bool)
        & (error.ravel() < 16)
        & (np.linalg.norm((back - points).reshape(-1, 2), axis=1) < 0.8)
    )
    old, new = points[keep, 0], now[keep, 0]
    if len(old) < max(4, len(points) * 0.25):
        return 0.0, 0.0, None, delta
    affine, inliers = cv2.estimateAffinePartial2D(old, new, ransacReprojThreshold=1.0)
    camera = 0.0
    residual = new - old
    if affine is not None:
        background = inliers.ravel().astype(bool)
        if background.sum() >= 8 and np.ptp(old[background] / [w, h], axis=0).min() > 0.38:
            predicted = old @ affine[:, :2].T + affine[:, 2]
            camera = float(
                np.median(np.linalg.norm(predicted[background] - old[background], axis=1))
            )
            residual = new - predicted
    moving = np.linalg.norm(residual, axis=1) > 0.85
    if moving.sum() < 4:
        return camera, 0.0, None, delta
    # Demand spatial support. One noisy vector cannot turn a frozen source into footage.
    subject = new[moving]
    nearby = np.linalg.norm(subject[:, None, :] - subject[None, :, :], axis=2) < min(w, h) * 0.19
    cluster = nearby[np.argmax(nearby.sum(axis=1))]
    if cluster.sum() < 4:
        return camera, 0.0, None, delta
    speed = float(np.median(np.linalg.norm(residual[moving][cluster], axis=1)))
    return camera, speed, np.median(subject[cluster], axis=0) / [w, h], delta


@dataclass
class _Scan:
    start: float
    seconds: float
    focus: np.ndarray
    flow: np.ndarray
    detail: np.ndarray
    crop_width: float | None = None
    hashes: tuple = ()
    green_horizon: bool = False


def green_horizon(rgb):
    """Look for an extended strip of foliage colour, excluding sky, ice and open water."""
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    green = (h >= 30) & (h < 75) & (s > 50) & (v > 18)
    band = green[len(h) // 5 : 3 * len(h) // 4]
    return bool(band.size and np.mean(band.mean(axis=1) > 0.23) > 0.06)


def _scan(path, asset, *, fine=False):
    """Read a bounded sample of the verified local interval. FFmpeg applies rotation."""
    start, seconds = asset.get("clip_window") or (
        0.0,
        asset.get("analysis_window_seconds") or asset["duration"],
    )
    if seconds > MAX_SCAN:
        peak = max(asset["frame_evidence"], key=lambda f: f["subject_score"] + f["quality_score"])
        start = max(start, min(start + seconds - MAX_SCAN, peak["timestamp_s"] - MAX_SCAN / 2))
        seconds = MAX_SCAN
    stride = 4 if fine else 1
    stream = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-threads",
            "2",
            "-ss",
            str(start),
            "-t",
            str(seconds),
            "-i",
            str(path),
            "-an",
            "-vf",
            f"fps={SAMPLE_HZ * stride},scale=288:288:force_original_aspect_ratio=decrease",
            "-frames:v",
            str(MAX_SCAN * SAMPLE_HZ * stride),
            "-c:v",
            "ppm",
            "-f",
            "image2pipe",
            "-",
        ],
        timeout=65,
    )
    if not stream.startswith(b"P6\n"):
        raise ValueError("unreadable verified clip")
    _, dims, _, _ = stream.split(b"\n", 3)
    width, height = map(int, dims.split())
    header = len(dims) + 8
    samples = np.frombuffer(stream, np.uint8).reshape(-1, header + width * height * 3)
    prior = None
    focus, flow, detail, hashes, horizons = [], [], [], [], []
    for i, sample in enumerate(samples[::stride]):
        rgb = sample[header:].reshape(height, width, 3)
        if i % SAMPLE_HZ == 0 and asset.get("visual_use", {}).get("role") == "action":
            horizons.append(green_horizon(rgb))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        hashes.append(diversity.fingerprint(gray))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        detail.append(min(1.0, sharpness / 220) * min(1.0, gray.mean() / 55))
        gray = cv2.GaussianBlur(gray, (5, 5), 0.8)
        target = np.array(_salient(rgb, gray, faces=i % SAMPLE_HZ == 0))
        if prior is not None:
            camera, subject, center, delta = _movement(prior, gray)
            # Breaking waves and quick actions can move beyond the tracker
            # between 4 Hz samples. Require independent short-lag tracks,
            # never promote raw pixel changes to motion.
            if fine and max(camera, subject) < 0.55 and 2 < delta < 48:
                last = prior
                intervals = []
                for mid in samples[(i - 1) * stride + 1 : i * stride + 1]:
                    small = cv2.cvtColor(mid[header:].reshape(height, width, 3), cv2.COLOR_RGB2GRAY)
                    small = cv2.GaussianBlur(small, (5, 5), 0.8)
                    intervals.append(_movement(last, small)[:2])
                    last = small
                camera, subject = np.median(intervals, axis=0)
            if center is not None:
                # In parallax or camera motion, residual flow can belong to foreground
                # rocks or branches. Bound its influence over the actual visual focus.
                weight = 0.18 if camera > 0.55 or subject > 5 else 0.50
                target += weight * np.clip(center - target, -0.16, 0.16)
            flow.append((camera, subject, delta))
        focus.append(target)
        prior = gray
    scan = _Scan(
        start,
        min(seconds, len(samples) / (SAMPLE_HZ * stride)),
        np.array(focus),
        np.array(flow),
        np.array(detail),
        height * 9 / 16 if height * 9 / 16 < width / 2 else None,
        tuple(hashes),
        bool(horizons and sum(horizons) > len(horizons) / 2),
    )
    if (
        not fine
        and asset.get("visual_use")
        and len(flow) > 6
        and np.mean(scan.flow[:, 2] > 2) > 0.5
        and not _best(scan, 1.6, [])
    ):
        return _scan(path, asset, fine=True)
    return scan


def _best(scan, duration, used):
    """Select a shot with sustained movement and reject cuts, freeze tails and looped intervals."""
    candidates = []
    length = max(2, round(duration * SAMPLE_HZ))
    for i in range(len(scan.focus) - length + 1):
        offset = i / SAMPLE_HZ
        start = scan.start + offset
        if offset + duration + 0.075 > scan.seconds or any(
            a < start + duration and b > start for a, b in used
        ):
            continue
        camera, subject, delta = scan.flow[i : i + length - 1].T
        if delta.max() > 48 or delta[-1] < 0.25 or np.any((delta[1:] < 0.25) & (delta[:-1] < 0.25)):
            continue
        active = (camera > 0.55) | (subject > 0.85)
        # In a narrow portrait crop a fast lateral sweep can lose the
        # subject between tracking samples. Prefer a neighboring passage
        # when the motion repeatedly crosses the available look room.
        velocity = np.maximum(camera, subject)
        if scan.crop_width:
            sweeps = velocity > 0.15 * scan.crop_width
            # Large changes without a stable global transform may be
            # camera shake misclassified as independent subject movement.
            unstable = (camera == 0) & (delta > 0.1 * 255)
            if sweeps.sum() >= 2 or unstable.mean() > 0.5:
                continue
        if active.mean() < 0.36 or velocity.mean() < 0.9:
            continue
        strength = float(np.minimum(1, velocity / 3.0).mean())
        score = 0.55 * strength + 0.3 * active.mean() + 0.15 * scan.detail[i : i + length].mean()
        if scan.crop_width:
            score -= 0.12 * min(1.0, max(0.0, velocity.max() / scan.crop_width - 0.1) * 10)
        # If two windows are similarly active, leave room for a later cut. A
        # choice in the middle can strand usable action in two short tails.
        left = max([scan.start] + [b for _, b in used if b <= start])
        right = min([scan.start + scan.seconds] + [a for a, _ in used if a >= start + duration])
        # Avoid stranding a fragment just shorter than the next typical take.
        minimum = min(3.0, max(2.4, duration))
        score -= 0.08 * sum(
            span / minimum
            for span in (start - left, right - start - duration)
            if 0 < span < minimum
        )
        camera_moves = (camera > 0.55).mean() > 0.25
        # Perspective parallax leaves residuals even in a static landscape. Report
        # subject motion alongside a moving camera only for dominant local tracks.
        subject_moves = (subject > 0.85).mean() > 0.25 and (
            not camera_moves or (subject > np.maximum(3.0, camera * 2)).mean() > 0.5
        )
        kind = (
            "mixed" if camera_moves and subject_moves else "camera" if camera_moves else "subject"
        )
        locations = scan.focus[i : i + length]
        center = np.median(locations, axis=0)
        score -= min(0.25, float(np.std(locations[:, 0])) * 1.4)
        # A single smooth trajectory resists frame-to-frame saliency jitter. Leave camera
        # movement intact when a source already pans, tilts or zooms.
        step = max(1, length // 3)
        drift = np.median(locations[-step:], axis=0) - np.median(locations[:step], axis=0)
        drift = np.clip(drift, -0.14, 0.14) if subject_moves and not camera_moves else np.zeros(2)
        candidates.append(
            (
                float(score),
                dict(
                    local_start=start,
                    motion_type=kind,
                    moving=True,
                    focus=center.tolist(),
                    tracking=drift.tolist(),
                    effect="track_subject" if np.linalg.norm(drift) > 0.02 else "natural",
                    sample_hz=SAMPLE_HZ,
                    camera_px=round(float(camera.mean()), 3),
                    local_residual_px=round(float(subject.mean()), 3),
                    active_fraction=round(float(active.mean()), 3),
                ),
            )
        )
    return max(candidates, key=lambda x: x[0], default=None)


def active_photo(image):
    """Exclude symmetric black mattes baked into a source JPEG, before focus or cover."""
    # Inspect both ends at once. Do not trim a shadow or a single dark horizon.
    sample = image.convert("L")
    sample.thumbnail((720, 720))
    pixels = np.asarray(sample)
    bounds = []
    for axis, length in ((pixels.T, image.width), (pixels, image.height)):
        active = np.flatnonzero(axis.max(axis=1) > 14)
        if active.size:
            lo, hi = int(active[0]), len(axis) - int(active[-1]) - 1
            if (
                min(lo, hi) >= 0.025 * len(axis)
                and max(lo, hi) < 0.32 * len(axis)
                and abs(lo - hi) <= 0.012 * len(axis)
            ):
                bounds.append(
                    (
                        math.ceil((lo + 1) * length / len(axis)),
                        length - math.ceil((hi + 1) * length / len(axis)),
                    )
                )
                continue
        bounds.append((0, length))
    (left, right), (top, bottom) = bounds
    if not left and not top:
        return image
    return image.crop((left, top, right, bottom))


def _still(path, asset=None):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        trimmed = active_photo(image)
        matte = trimmed.size != image.size
        image = trimmed
        focus = still_focus(image, asset)
        thumb = np.asarray(image.convert("RGB").resize(_size(*image.size)))
        lab = cv2.cvtColor(thumb, cv2.COLOR_RGB2LAB)
        detail = cv2.Laplacian(lab[:, :, 0], cv2.CV_32F).var()
        contrast = min(1.0, float(lab[:, :, 0].std()) / 55)
        chroma = min(1.0, float(np.linalg.norm(lab[:, :, 1:].std(axis=(0, 1)))) / 18)
        return 0.30 * contrast + 0.30 * min(1.0, float(detail) / 600) + 0.40 * chroma, focus, matte


def _name(topic):
    words = re.findall(r"[^\W_]+", topic.get("primary_subject", ""))
    if topic.get("category", "").casefold() in {"geography", "nature", "history", "space"}:
        # "Place + landscape" may have several terrain labels in stock metadata.
        terrain = {
            "mount",
            "mountain",
            "lake",
            "ocean",
            "sea",
            "range",
            "island",
            "river",
            "bay",
            "park",
            "national",
            "falls",
            "glacier",
            "ice",
            "sheet",
            "volcano",
        }
        words = [word for word in words if word.casefold() not in terrain] or words
    return words


def named_sources(topic: dict, media: dict) -> set[str]:
    """A relevance preference only. Search queries and same-provider proximity are not proof."""
    words = _name(topic)
    if not words:
        return set()
    pattern = r"\b" + r"[\W_]+".join(map(re.escape, words)) + r"s?\b"
    return {
        key
        for key, m in media.items()
        if not m.get("context_only")
        and any(
            re.search(pattern, text, re.I)
            for text in (
                m.get("title") or "",
                m.get("description") or "",
                unquote(urlsplit(m.get("source_page_url") or "").path),
            )
        )
    }


def visual_terms(text):
    """Concrete overlaps in approved media metadata, never the search query."""
    text = re.sub(r"\b(sank|sunk|sinks|sinking)\b", "sink", text, flags=re.I)
    return set(re.findall(r"[a-z]{4,}", text.casefold())) - {
        "about",
        "after",
        "also",
        "another",
        "before",
        "from",
        "have",
        "here",
        "into",
        "more",
        "over",
        "photo",
        "shows",
        "some",
        "that",
        "their",
        "them",
        "then",
        "these",
        "they",
        "this",
        "those",
        "through",
        "video",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "your",
    }


def preferred_stills(keys, media, paths, *, historical=False):
    """Avoid carcasses in live portraits and vacation groups in historical accounts.

    Compare two prompt pairs on the existing pinned model. No new downloads
    or changes to acceptance, attribution or subject verification.
    """
    from core.config import load_config
    from core.exceptions import ModelError
    from vision.embeddings import EmbeddingEngine
    from vision.model_manager import ClipModelManager

    config = load_config()
    if not (config.model_dir / "onnx/vision_model.onnx").is_file():
        return set(keys)
    engine = EmbeddingEngine(
        config.settings, ClipModelManager(config.settings, model_dir=config.model_dir)
    )
    try:
        scores = (
            engine.encode_images([(paths[k], media[k]["content_sha256"]) for k in keys])
            @ engine.encode_texts(
                [
                    "tourists posing for a group photo on holiday",
                    "an archival photograph of a historic event",
                    "a tour group of hikers on vacation",
                    "a landscape with no people",
                ]
                if historical
                else [
                    "a photograph of a dead animal carcass",
                    "a photograph of a living animal in motion",
                    "a close view of a decaying corpse",
                    "a close view of a living animal",
                ]
            ).T
        )
    except (ModelError, OSError):
        return set(keys)
    keep = {
        k
        for k, (a, b, c, d) in zip(keys, scores, strict=True)
        if a <= b or c <= d or (historical and media[k].get("event_image"))
    }
    return keep if len(keep) >= 3 else set(keys)


def vessel_loss(words, media):
    """Avoid portraying a lost ship as the rescue craft later in an archival story."""
    at = next(
        (
            w["start"]
            for w in words
            if re.fullmatch(r"(?:sank|sunk|sinks|sinking)[.,!?]?", w.get("display", ""), re.I)
        ),
        None,
    )
    titles = {
        k: re.sub(r"(?<=[a-z])(?=[A-Z])", " ", m.get("title") or "") for k, m in media.items()
    }
    names = set()
    for label in titles.values():
        if match := re.search(r"\b([A-Z][\w-]+) (?:Final )?[Ss]inking\b", label):
            names.add(match[1].lower())
    if at is None and names:
        at = next(
            (
                w["start"]
                for w in words
                if re.fullmatch(
                    r"(?:destroyed|crushed|wrecked|stranded|lifeboats?)[.,!?]?",
                    w.get("display", ""),
                    re.I,
                )
            ),
            None,
        )
    if at is None:
        return None, set()
    return _frame(at), {
        k
        for k, label in titles.items()
        if names.intersection(visual_terms(label))
        or re.search(r"\b(?:under (?:full )?sail|ship|trapped in .*ice)\b", label, re.I)
    }


def event_landmarks(words, media):
    """Reserve named archive views for the matching stops of a journey."""
    text = " ".join(w.get("display", "") for w in words)
    places = set(
        re.findall(r"\b[A-Z][a-z]{3,} (?:Island|Sea|River|Bay|Lake|Strait|Harbor|Pass)\b", text)
    )
    if len(places) < 2:
        return {}
    return {
        key: name.split()[0].lower()
        for key, item in media.items()
        for name in sorted(places)
        if re.search(rf"\b{name}\b", item.get("title") or "", re.I)
    }


def eligible_activity(media, scene):
    if ids := media.get("visual_use", {}).get("segments"):
        return set(scene["segment_ids"]) <= set(ids) and bool(
            set(scene["claim_ids"]).intersection(media["activity_claims"])
        )
    return bool(
        set(scene["claim_ids"]).intersection(media["activity_claims"])
    ) and location_matches(media, scene.get("narration"))


def footage_windows(audio, scans):
    """Pace scarce B-roll across the portion of the story where it can be shown."""
    if not scans or any(not audio["media"][k].get("activity_claims") for k in scans):
        return [(0, _frame(audio["duration"]))]
    return [
        (_frame(s["start"]), _frame(s["end"]))
        for s in audio["scenes"]
        if any(eligible_activity(audio["media"][k], s) for k in scans)
    ]


def linger_on_action(shots, words, scans):
    """Give an action time to play out between two stills on the same beat.

    Cut only on aligned words, recheck the whole interval and leave repeated
    takes untouched so that different views never share source time.
    """
    counts = Counter(s["identity"] for s in shots)
    marks = {_frame(w["start"]) for w in words}
    for i, s in enumerate(shots):
        if not s["moving"] or counts[s["identity"]] != 1:
            continue
        left, right = s["start_frame"], s["end_frame"]
        starts, ends = {left}, {right}
        for j in (i - 1, i + 1):
            if not (0 <= j < len(shots)):
                continue
            neighbor = shots[j]
            if neighbor["moving"] or neighbor["scene_ids"] != s["scene_ids"]:
                continue
            if j < i:
                starts.update(m for m in marks if neighbor["start_frame"] + 46 <= m < left)
            else:
                ends.update(m for m in marks if right < m <= neighbor["end_frame"] - 46)
        spans = sorted(
            (b - a, a, b) for a in starts for b in ends if right - left + 6 <= b - a <= 105
        )
        for length, a, b in reversed(spans):
            longer = _best(scans[s["media_id"]], length / FPS, [])
            if not longer:
                continue
            base = s["source_start"] - s["local_start"]
            s.update(longer[1], start_frame=a, end_frame=b, duration=length / FPS)
            s["source_start"] = base + s["local_start"]
            if a != left:
                before = shots[i - 1]
                before.update(end_frame=a, duration=(a - before["start_frame"]) / FPS)
            if b != right:
                after = shots[i + 1]
                after.update(start_frame=b, duration=(after["end_frame"] - b) / FPS)
            break


def plan(audio: dict, paths: dict[str, Path], topic: dict | None = None) -> list[dict]:
    """Choose only licensed subject context. Claim and scene IDs follow the aligned speech."""
    if not 0 < _frame(audio["duration"]) < 60 * FPS:
        raise ValueError("invalid production duration")
    scans, stills = {}, {}
    for key, path in paths.items():
        m = audio["media"][key]
        if (
            m["license_status"] != "verified"
            or m["decision"] != "accepted"
            or not m["attribution_text"]
        ):
            raise ValueError("unapproved shot source")
        if m["media_type"] == "image":
            stills[key] = _still(path, m)
        elif m.get("subject_status") == "verified" and len(m.get("frame_evidence", [])) >= 3:
            scans[key] = _scan(path, m)
    topic = topic or {}
    directed = bool(paths) and all(audio["media"][k].get("visual_use") for k in paths)
    if (
        directed
        and historical(topic)
        and re.search(r"\b(?:antarctic[a]?|polar|pack ice)\b", topic["primary_subject"], re.I)
    ):
        # A stock search can match the action but show a tree-lined
        # recreational shoreline in the middle of an ice-bound voyage.
        scans = {k: scan for k, scan in scans.items() if not scan.green_horizon}
    grid = []
    named = named_sources(topic, audio["media"])
    words = audio.get("words", [])
    products = screen_products(audio["media"], " ".join(w.get("display", "") for w in words))
    subject = visual_terms(topic.get("primary_subject", ""))
    narration = visual_terms(" ".join(w.get("display", "") for w in words))
    details = {
        k: (
            visual_terms(
                re.sub(r"(?<=[a-z])(?=[A-Z])", " ", m.get("title") or "")
                + " "
                + (m.get("description") or "")
            )
            - subject
        )
        & narration
        for k, m in audio["media"].items()
    }
    # With several explicitly identified animals available, use those for
    # portraits. An unnamed but verified image can still illustrate a specific
    # detail of the story. These matches confer no evidence or rights status.
    portraits = (
        topic.get("category", "").casefold() == "animals" and len(named & stills.keys()) >= 2
    )
    extended = audio["duration"] >= 40
    event_set = {k for k, m in audio["media"].items() if m.get("event_image") and k in named}
    landmarks = (
        event_landmarks(words, audio["media"])
        if extended and any(m.get("event_image") for m in audio["media"].values())
        else {}
    )
    usable = set(stills)
    if (
        extended
        and (portraits or (event_set and len(event_set) < len(stills)))
        and len(stills) > 3
        and all(audio["media"][k].get("content_sha256") for k in stills)
    ):
        usable = preferred_stills(list(stills), audio["media"], paths, historical=not portraits)
    named_place = bool(named) and topic.get("category", "").casefold() in {
        "nature",
        "geography",
        "history",
        "space",
    }
    counts = Counter()
    stops_at = {
        place: [_frame(w["start"]) for w in words if place in visual_terms(w.get("display", ""))]
        for place in set(landmarks.values())
    }
    loss, ship_views = (
        vessel_loss(words, audio["media"])
        if extended and any(m.get("event_image") for m in audio["media"].values())
        else (None, set())
    )
    used = {key: [] for key in scans}
    # A location may appear only in the setup. Do not reserve its footage
    # for later scenes where it would be misleading to show it.
    target = TARGET_MOVING
    windows = [(0, _frame(audio["duration"]))]
    if extended and len(usable) >= 3:
        windows = footage_windows(audio, scans)
        available = sum(scan.seconds for scan in scans.values()) * FPS
        capacity = sum(b - a for a, b in windows)
        target *= min(1, available / max(1, capacity))
    shots = []
    moving_frames = 0
    still_count = 0
    for n, (start, end) in enumerate(diversity.windows(audio) if directed else beats(audio)):
        duration = (end - start) / FPS
        moving_goal = target * sum(max(0, min(b, end) - a) for a, b in windows)
        scenes = [
            s for s in audio["scenes"] if _frame(s["start"]) < end and _frame(s["end"]) > start
        ]
        if not scenes:
            raise ValueError("unaligned visual shot")
        spoken = visual_terms(
            " ".join(w.get("display", "") for w in words if start <= _frame(w["start"]) < end)
        )
        stops = spoken.intersection(landmarks.values())
        for group in audio.get("subtitles", []):
            midpoint = (group["start"] + group.get("end", group["start"])) / 2
            if start <= _frame(midpoint) < end:
                spoken.update(visual_terms(" ".join(group.get("tokens", []))))
        options = []
        for key in paths:
            m = audio["media"][key]
            preferred = all(s["media_id"] == key for s in scenes)
            allowed = m.get("visual_use", {}).get("segments")
            if (
                directed
                and allowed
                and not all(set(s["segment_ids"]) <= set(allowed) for s in scenes)
            ):
                continue
            if m.get("activity_claims"):
                # Activity B-roll is illustration only. Keep it off the hook
                # and only on narration supported by the mapped claims.
                if n == 0 or not all(eligible_activity(m, s) for s in scenes):
                    continue
            elif m.get("context_only") and (not preferred or n == 0):
                continue
            if any(s.get("depiction") == "direct" and s["media_id"] != key for s in scenes):
                continue
            picture = key in stills
            if (
                loss is not None
                and start > loss
                and key in ship_views
                and len(usable - ship_views) >= 3
                and not any(s.get("depiction") == "direct" for s in scenes)
            ):
                continue
            if (
                picture
                and key not in usable
                and not any(s.get("depiction") == "direct" for s in scenes)
            ):
                continue
            if (
                products
                and screen_photo(m)
                and key not in products
                and not any(s.get("depiction") == "direct" for s in scenes)
            ):
                # A generic app listing can advertise a different product.
                continue
            if picture:
                quality, focus, matte = stills[key]
                layout = (
                    "diagram"
                    if re.search(
                        r"\b(map|diagram|infographic|chart|comparison)\b",
                        m.get("title") or "",
                        re.I,
                    )
                    else "cover"
                )
                info = dict(
                    local_start=0.0,
                    motion_type="animated_still",
                    moving=False,
                    focus=list(focus),
                    layout=layout,
                )
                if matte:
                    info["source_matte_removed"] = True
                weight = 0.25 * quality - 0.5 * (layout == "diagram")
                if (
                    named_place
                    and key not in named
                    and any(c in named for c in stills)
                    and not (directed and m.get("event_image"))
                ):
                    continue
                if (
                    portraits
                    and key not in named
                    and len(details[key]) < 2
                    and not (
                        extended
                        and n
                        and m.get("subject_status") == "verified"
                        and not m.get("context_only")
                    )
                    and not any(s.get("depiction") == "direct" for s in scenes)
                ):
                    continue
            elif key in scans:
                option = _best(scans[key], duration, used[key])
                if not option:
                    continue
                quality, info = option
                info["layout"] = "cover"
                weight = 0.44 * quality + (
                    0 if directed else 0.30 if moving_frames < moving_goal else -0.18
                )
                if (
                    not directed
                    and target < TARGET_MOVING
                    and moving_frames + (end - start) / 2 > moving_goal
                ):
                    weight -= 1.05
                if (
                    not directed
                    and extended
                    and windows
                    and used[key]
                    and start < (windows[0][0] + windows[-1][1]) / 2
                    and not _best(
                        scans[key],
                        2.8,
                        [*used[key], (info["local_start"], info["local_start"] + duration)],
                    )
                ):
                    # Different encoders move the best interval by a few frames.
                    # Budget the last usable take, not just the file's duration.
                    weight -= 2.0
                # Break up A/B/A/B patterns with a high-detail cutaway, even when
                # both sources have enough moving material for another interval.
                if (
                    (n == 2 or (n >= 3 and all(s["moving"] for s in shots[-3:])))
                    and all(s["moving"] for s in shots[-2:])
                    and key in {s["media_id"] for s in shots[-2:]}
                ):
                    weight -= 0.63
            else:
                continue
            # All candidates have passed semantic and rights gates. Prefer native portrait
            # detail, the approved contextual association and new views over repeats.
            width, height = m["width"], m["height"]
            detail = min(1.0, width / 1080, height / 1920)
            score = (
                weight
                + 0.42 * m["final_score"]
                + 0.22 * detail
                + 0.045 * preferred
                + 0.07 * (key in named)
                - 0.11 * (picture and counts[key] > 0)
                - 0.075 * counts[key]
            )
            if shots and shots[-1]["media_id"] == key:
                score -= 1.0
            if extended and picture:
                if key in landmarks:
                    place = landmarks[key]
                    if place in stops:
                        score += 0.38
                    elif stops or any(end <= at < end + 3 * FPS for at in stops_at[place]):
                        score -= 1.5
                    elif stops_at[place] and start > stops_at[place][-1] + 3 * FPS:
                        score -= 0.9
                    else:
                        score -= 0.23
                # Prefer fresh views between already seen photos. Do not
                # weaken subject or named-event guards to satisfy a quota.
                if counts[key] and key in {s["media_id"] for s in shots[-5:]}:
                    score -= 0.28
                if len(usable) >= 4 and len(shots) >= 2 and shots[-2]["media_id"] == key:
                    score -= 0.42
                if m.get("event_image"):
                    # A distinctive named location or outcome belongs on the
                    # corresponding beat, even if an archive omits the event name.
                    specific = details[key] - {"ship", "crew", "team", "people", "island"}
                    if specific & spoken:
                        score += 0.42
                    if "sink" in specific and "sink" not in spoken:
                        score -= 0.7
                score += 0.045 * (not counts[key])
                if event_set and key in event_set:
                    # Article illustrations with confirmed subject identity
                    # carry more of a historical story than generic portraits.
                    description = (m.get("description") or "").lower()
                    progress = start / (audio["duration"] * FPS)
                    score += 0.25
                    if re.search(r"\b(before|pre-\w+|prior to)\b", description):
                        score += 0.35 if progress < 0.3 else -0.75
                    elif re.search(r"\b(after|aftermath|remains of)\b", description):
                        score += 0.4 if progress > 0.8 else -0.85
                    elif len(event_set) > 2 and progress > 0.7:
                        score += 0.2
            if key in products:
                # Reserve a distinctive product shot for the hook and the
                # exact mention. Let eligible action footage carry other beats.
                info["display_focus"] = True
                if spoken & products[key]:
                    score += 1.25
                elif n:
                    score -= 1.4
            matched = details[key] & spoken
            if len(matched) >= 2:
                # A distinctive visible detail on this exact beat beats a generic portrait.
                score += 0.8
                info["matched_detail"] = sorted(matched)
            if directed:
                info["subject_named"] = key in named
                if picture and historical(topic):
                    caption = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", m.get("title") or "").casefold()
                    # Don't spend an archive of the turning point, or reveal
                    # the resolution, while establishing an earlier scene.
                    if re.search(r"\b(?:sinking|sank|sunk)\b", caption) and loss is not None:
                        if end <= loss:
                            continue
                        if start <= loss < end:
                            score += 2
                    if re.search(
                        r"\b(?:all safe|rescue[d]?|survivors?|reunion|homecoming|celebration|aftermath)\b",
                        caption,
                    ):
                        score += 1.6 if end == _frame(audio["duration"]) else -1.4
                    if (
                        n <= 1
                        and re.search(r"\b(?:trapped|crushed|squeezed|burning|flooded)\b", caption)
                        and not spoken.intersection(visual_terms(caption) - subject)
                    ):
                        score -= 0.8
                if m.get("event_image") and key not in named:
                    specific = details[key] - {"ship", "crew", "team", "people", "island"}
                    if "sink" in specific and "sink" not in spoken:
                        score -= 0.9
                if (
                    picture
                    and key in ship_views
                    and "sink" in details[key]
                    and "sink" not in spoken
                ):
                    score -= 1.2
                if info["moving"] and m.get("activity_claims"):
                    score += 0.13 * len(visual_terms(m["visual_use"]["concept"]) & spoken)
            options.append((score, key, info))
        if not options:
            raise ValueError("insufficient usable, distinct shot windows")
        if directed:
            grid.append((start, end, scenes, options))
            continue
        if extended and shots and not shots[-1]["moving"]:
            # A bonus for a place name must not turn two adjacent stills
            # into the same long hold with the crop restarted halfway.
            options = [o for o in options if o[1] != shots[-1]["media_id"]] or options
        _, key, info = max(options, key=lambda option: option[0])
        media = audio["media"][key]
        if info["moving"]:
            moving_frames += end - start
            # Avoid a jump in the middle of a single action if a continuous
            # moving take covers both beats without using a previous interval.
            if (
                shots
                and shots[-1]["media_id"] == key
                and shots[-1]["scene_ids"] == [s["scene_id"] for s in scenes]
            ):
                prev = shots[-1]
                span = (end - prev["start_frame"]) / FPS
                if span <= 4.5 and (continuous := _best(scans[key], span, used[key][:-1])):
                    _, take = continuous
                    prev.update(
                        take,
                        end_frame=end,
                        duration=span,
                        source_start=(media.get("analysis_window_start_s") or 0)
                        + take["local_start"],
                    )
                    used[key][-1] = (take["local_start"], take["local_start"] + span)
                    continue
            used[key].append((info["local_start"], info["local_start"] + duration))
        else:
            motions = ("push_in", "track", "pull_out", "diagonal", "reveal", "emphasis")
            info["effect"] = (
                motions[still_count % len(motions)] if info["layout"] == "cover" else "hold"
            )
            still_count += 1
        transition = "cut"
        if n and not info["moving"] and n % 2 == 0:
            transition = "crossfade"
        elif n >= 4 and n % 5 == 0:
            transition = "directional" if info["moving"] else "zoom"
        shots.append(
            dict(
                media_id=key,
                subject_named=key in named,
                kind=media["media_type"],
                duration=duration,
                start_frame=start,
                end_frame=end,
                source_start=(media.get("analysis_window_start_s") or 0) + info["local_start"],
                scene_ids=[s["scene_id"] for s in scenes],
                claim_ids=list(dict.fromkeys(cid for s in scenes for cid in s["claim_ids"])),
                depiction="contextual",
                transition=transition,
                transition_frames=0 if transition == "cut" else 5,
                **info,
            )
        )
        counts[key] += 1
    if directed:
        aliases = diversity.identities(paths, audio["media"], scans)
        if historical(topic):
            grid = list(diversity.archive_spacing(grid))
        shots = diversity.choose(grid, audio["media"], scans, aliases, _best, historical(topic))
        linger_on_action(shots, words, scans)
    return shots


@lru_cache(maxsize=4)
def _screen_shade(size, y):
    """Subdue competing small type on a screen without darkening the headline."""
    row = np.arange(size[1]) / size[1]
    mask = 164 * np.exp(-0.5 * ((row - y) / 0.102) ** 2)
    return Image.fromarray(mask.astype(np.uint8)[:, None]).resize(size)


def cover(
    image: Image.Image, size: tuple, shot: dict, progress: float, caption_y=0.665
) -> Image.Image:
    """Proportional floating-point source rectangle; never resample a previous frame."""
    if shot.get("layout") == "diagram":
        canvas = Image.new("RGB", size, "#10192d")
        diagram = ImageOps.contain(image, size, Image.Resampling.LANCZOS)
        canvas.paste(diagram, ((size[0] - diagram.width) // 2, (size[1] - diagram.height) // 2))
        return canvas
    w, h = image.size
    ratio = min(w / size[0], h / size[1])
    width, height = size[0] * ratio, size[1] * ratio
    x, y = shot["focus"]
    t = max(0.0, min(1.0, progress))
    t = t * t * (3 - 2 * t)
    effect = shot["effect"]
    zoom = 1.0
    if shot["moving"]:
        dx, dy = shot["tracking"]
        x += dx * (t - 0.5)
        y += dy * (t - 0.5)
    else:
        # Protect low-resolution crops. Keep the focal point in the same safe region.
        amount = max(0.12, min(0.21, min(width / 1080, height / 1920) * 0.25))
        if shot.get("display_focus"):
            amount = min(amount, 0.14)
        if effect == "emphasis":
            t = 1 - (1 - t) ** 2
        z = 1 - t if effect == "pull_out" else t
        zoom += amount * z
        if effect in {"track", "diagonal", "reveal"}:
            zoom += 0.075 * (1 - z)
            if effect != "reveal":
                x += (0.045 if shot.get("display_focus") else 0.14) * width / w * (t - 0.5)
            if effect != "track":
                y -= 0.095 * height / h * (t - 0.5)
    width /= zoom
    height /= zoom
    left = max(0.0, min(w - width, x * w - width * 0.5))
    top = max(0.0, min(h - height, y * h - height * 0.45))
    result = image.resize(
        size, Image.Resampling.BICUBIC, (left, top, min(w, left + width), min(h, top + height))
    )
    if shot.get("display_focus"):
        result.paste((6, 10, 18), (0, 0, *size), _screen_shade(tuple(size), caption_y))
    return result
