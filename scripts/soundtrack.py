"""Original instrumental scores and a sample-locked voice-first mix, rendered offline."""

import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from scripts.run_phase4 import RATE, limit_peaks, meter, pcm16, readwav, sha, wav, write
from storytelling.integrity import digest

LIBRARY = Path(__file__).resolve().parents[1] / "assets" / "sound"
MANIFEST = json.loads((LIBRARY / "library.json").read_text())
SCORES = MANIFEST["tracks"]
PALETTES = (
    (r"glacier|ice sheet|polar|arctic|antarctic|snow", ("Light Through Ice",)),
    (r"ocean|marine|sea |underwater|coral|reef|aquatic", ("Below the Line", "Light Through Ice")),
    (r"animal|wildlife|insect|bird", ("Little Steps", "Relay")),
    (r"astronomy|space|planet|galaxy", ("Below the Line", "Light Through Ice")),
    (
        r"history|historical|archaeolog|real-life|myster|unexplained",
        ("Below the Line", "Light Through Ice"),
    ),
    (r"nature|geography|earth", ("Light Through Ice", "Little Steps")),
    (r"science|technology|invention", ("Relay", "Light Through Ice")),
)
EDITION = 2


def select_score(topic, previous=None):
    """Lead with the closest mood. Rotate away from the last ready cut when possible."""
    context = f"{topic.get('primary_subject', '')} {topic.get('category', '')}".lower()
    pool = next((p for pattern, p in PALETTES if re.search(pattern, context)), None)
    if pool is None:
        seed = int(digest([context, topic.get("topic_id", "")])[:8], 16)
        pool = ("Relay", "Little Steps")[:: 1 if seed % 2 else -1]
    return next((score for score in pool if score != previous), pool[0])


def recording(title):
    entry = SCORES[title]
    path = LIBRARY / entry["filename"]
    if path.resolve().parent != LIBRARY or sha(path) != entry["sha256"]:
        raise ValueError("unrecognized soundtrack file")
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-t",
            "60",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "-",
        ],
        timeout=30,
    )
    clip = np.frombuffer(raw, dtype="<f4").astype(float)
    if (
        abs(len(clip) - RATE * entry["duration"]) > 48
        or not np.all(np.isfinite(clip))
        or np.std(clip) < 0.001
    ):
        raise ValueError("invalid soundtrack")
    return clip


def instrumental(title, samples, accents=()):
    """Edit the checked recording to length, crossfading only when a repeat is needed."""
    if not 0 < samples < 60 * RATE or SCORES[title]["mood"] == "transition":
        raise ValueError("invalid score duration or type")
    if len(accents) > 2 or any(not 0 <= x < samples / RATE for x in accents):
        raise ValueError("invalid reveal cue(s)")
    source = recording(title)
    if len(source) < RATE * 4:
        raise ValueError("insufficient music")
    track = source.copy()
    overlap = RATE
    phase = np.linspace(0, np.pi / 2, overlap)
    while len(track) < samples:
        tail = track[-overlap:] * np.cos(phase) + source[:overlap] * np.sin(phase)
        track = np.concatenate([track[:-overlap], tail, source[overlap:]])
    track = track[:samples]
    if accents:
        cue = recording("Silk")
        cue *= np.std(track) / max(np.std(cue), 1e-6) * 0.55
        for pos in accents:
            start = round(pos * RATE)
            stop = min(len(track), start + len(cue))
            track[start:stop] += cue[: stop - start]
    return track


def _db(x):
    return 20 * math.log10(max(1e-12, np.sqrt(np.mean(x * x))))


def _envelope(clean):
    # Sidechain detector on 10 ms RMS blocks. Anticipate consonants by
    # 40 ms. Ease back up during pauses instead of pumping between syllables.
    step = RATE // 100
    blocks = np.pad(clean, (0, -len(clean) % step)).reshape(-1, step)
    level = np.sqrt((blocks**2).mean(axis=1))
    if not np.max(level) > 1e-3:
        raise ValueError("missing speech")
    gate = level > level.max() * 0.065
    held = maximum_filter1d(gate, size=13, origin=2).astype(float)
    smooth = uniform_filter1d(held, 8)
    gain = 10 ** ((1 - smooth) * 4.5 / 20)
    return np.interp(np.arange(len(clean)), np.arange(len(gain)) * step, gain), np.repeat(
        gate, step
    )[: len(clean)]


def mix(wav_path: Path, out: Path, topic: dict, *, accent_seconds=(), previous=None):
    """Keep the approved aligned master immutable. Write a mix and isolated post-fader stem."""
    clean = readwav(wav_path).astype(float) / 32768
    if not RATE // 2 <= len(clean) < 60 * RATE:
        raise ValueError("invalid mix length")
    out.mkdir(parents=True, exist_ok=True)
    title = select_score(topic, previous)
    music = instrumental(title, len(clean), accent_seconds)
    gain, active = _envelope(clean)
    music *= gain
    fade_in, fade_out = int(0.045 * RATE), int(min(0.52 * RATE, 0.22 * len(clean)))
    music[:fade_in] *= np.linspace(0, 1, fade_in)
    music[-fade_out:] *= np.linspace(1, 0, fade_out)
    music *= 10 ** ((_db(clean[active]) - _db(music[active]) - 19.0) / 20)
    mix_path = out / "mix.wav"
    stem = out / "music.wav"
    original = meter(wav_path)
    multiplier = 10 ** ((-15.3 - original["lufs"]) / 20)
    for attempt in range(2):
        signal = (clean + music) * multiplier
        limiter = limit_peaks(signal)
        wav(mix_path, pcm16(signal * limiter), RATE)
        measured = meter(mix_path)
        if attempt or -15.75 <= measured["lufs"] <= -14.75:
            break
        multiplier *= 10 ** ((-15.3 - measured["lufs"]) / 20)
    bed = music * multiplier * limiter
    narration = clean * multiplier * limiter
    wav(stem, pcm16(bed), RATE)
    data = dict(
        schema_version=EDITION,
        title=title,
        previous_score=previous,
        credit=f"Music — {title}, created for ContentMaker with OpenAI Sound.",
        source=MANIFEST["source"],
        source_sha256=SCORES[title]["sha256"],
        recording=SCORES[title],
        license=MANIFEST["license"],
        rights=MANIFEST["terms"],
        mood=SCORES[title]["mood"],
        crossfade_seconds=1 if len(clean) > SCORES[title]["duration"] * RATE else 0,
        effect=SCORES["Silk"] if accent_seconds else None,
        accent_seconds=list(accent_seconds),
        duration=len(clean) / RATE,
        sample_rate=RATE,
        mix=mix_path.name,
        stem=stem.name,
        stem_sha256=sha(stem),
        mix_sha256=sha(mix_path),
        clean_sha256=sha(wav_path),
        clean_meter=original,
        mix_meter=measured,
        speech_over_music_db=round(_db(narration[active]) - _db(bed[active]), 2),
        duck_range_db=4.5,
        limited_fraction=round(float(np.mean(limiter < 0.999)), 4),
    )
    write(out / "music_manifest.json", data)
    return mix_path, data


def inspect_mix(mp4: Path, clean_wav: Path, mixed_wav: Path):
    """Cross-check AAC against both stems. Correlate the music after removing speech."""
    clean = readwav(clean_wav).astype(float) / 32768
    master = readwav(mixed_wav).astype(float) / 32768
    stem = mixed_wav.with_name("music.wav")
    data = json.loads(mixed_wav.with_name("music_manifest.json").read_text())
    music = readwav(stem).astype(float) / 32768
    if not (
        len(clean) == len(master) == len(music)
        and data["clean_sha256"] == sha(clean_wav)
        and data["mix_sha256"] == sha(mixed_wav)
        and data["stem_sha256"] == sha(stem)
    ):
        raise ValueError("invalid stem identity or duration")
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-i",
            str(mp4),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "s16le",
            "-",
        ],
        timeout=90,
    )
    aac = np.frombuffer(raw, dtype="<i2").astype(float)[: len(clean)] / 32768
    n = len(aac)
    if len(clean) - n > 48 or np.max(np.abs(aac)) >= 0.999:
        raise ValueError("truncated or clipped AAC")
    processed = master[:n] - music[:n]
    measured = meter(mp4)
    speech_corr = float(np.corrcoef(processed, clean[:n])[0, 1])
    encoded_corr = float(np.corrcoef(aac, master[:n])[0, 1])
    # Check each approximately one-second window, including the opening and ending.
    windows = np.array_split(np.arange(n), max(1, round(n / RATE)))
    residual = aac - processed
    correlations = [float(np.corrcoef(music[w], residual[w])[0, 1]) for w in windows]
    if not (
        speech_corr > 0.95
        and encoded_corr > 0.985
        and all(c > 0.65 for c in correlations)
        and all(_db(music[w]) > -60 for w in windows)
    ):
        raise ValueError("narration or music absent from encoded mix")
    if measured["true_peak_dbtp"] > -1 or not -16.5 <= measured["lufs"] <= -13.9:
        raise ValueError(f"unsafe or unbalanced output level {measured}")
    return dict(
        **measured,
        narration_correlation=speech_corr,
        master_correlation=encoded_corr,
        music_windows=len(windows),
        minimum_music_correlation=min(correlations),
        speech_over_music_db=data["speech_over_music_db"],
    )
