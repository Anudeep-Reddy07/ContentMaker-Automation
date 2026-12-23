"""Original instrumental scores and a sample-locked voice-first mix, rendered offline."""

import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import resample_poly

from scripts.run_phase4 import RATE, limit_peaks, meter, pcm16, readwav, sha, wav, write
from storytelling.integrity import digest

# Original scores. Each includes four harmonies and a syncopated eight-beat
# motif in MIDI note numbers. A slash separates the two melodic phrases.
# The backing, countermelody and percussion enter and leave over eight bars.
SCORES = {
    "Prism Run": (
        114,
        "curious",
        ("D", "G", "Bm", "A"),
        "78 81 . 83 . 81 76 . / 74 . 78 79 . . 76 .",
    ),
    "Little Steps": (
        106,
        "playful",
        ("C", "Am", "F", "G"),
        "76 . 79 . 84 83 . 79 / . 76 74 . 72 . . 67",
    ),
    "High Current": (
        101,
        "adventurous",
        ("Em", "G", "C", "D"),
        "71 . 76 . 78 . . 79 / 83 . . 81 . 78 74 .",
    ),
    "Light Through Ice": (
        88,
        "cinematic",
        ("Bm", "D", "A", "G"),
        "78 . . . 81 78 . . / 76 . . 74 . . 71 .",
    ),
    "Silver Orbit": (
        82,
        "mysterious",
        ("Am", "Em", "F", "Dm"),
        "72 . . 76 . . . 79 / 83 . . . . 79 . 76",
    ),
    "Below the Line": (
        92,
        "suspenseful",
        ("Dm", "Am", "G", "Em"),
        "69 . 72 . . 76 . . / . 79 . . 76 . 72 .",
    ),
    "Paper Trails": (
        95,
        "dramatic",
        ("Em", "C", "Am", "Bm"),
        "76 . 71 . . 74 76 . / 79 . . 76 . 71 . .",
    ),
    "Relay": (117, "modern", ("G", "D", "Em", "C"), "79 78 . 74 . 71 74 . / . 78 81 . 78 . 74 ."),
}
HARMONY = {
    "C": (48, 52, 55, 62),
    "D": (50, 54, 57, 64),
    "Dm": (50, 53, 57, 64),
    "Em": (52, 55, 59, 66),
    "F": (53, 57, 60, 67),
    "G": (43, 47, 50, 57),
    "A": (45, 49, 52, 59),
    "Am": (45, 48, 52, 59),
    "Bm": (47, 50, 54, 61),
}
PALETTES = (
    (r"ocean|marine|sea |underwater|coral|reef|aquatic", ("Below the Line", "Silver Orbit")),
    (r"animal|wildlife|insect|bird", ("Prism Run", "Little Steps", "High Current")),
    (r"astronomy|space|planet|galaxy", ("Silver Orbit", "Light Through Ice")),
    (r"history|historical|archaeolog|real-life", ("Paper Trails", "High Current")),
    (r"myster|unexplained", ("Below the Line", "Paper Trails")),
    (r"nature|geography|earth", ("Light Through Ice", "High Current")),
    (r"science|technology|invention", ("Relay", "Prism Run")),
)
SYNTH_RATE = RATE // 2
EDITION = 1


def select_score(topic):
    context = f"{topic.get('primary_subject', '')} {topic.get('category', '')}".lower()
    pool = next(
        (p for pattern, p in PALETTES if re.search(pattern, context)), ("Relay", "Little Steps")
    )
    seed = int(digest([context, topic.get("topic_id", "")])[:8], 16)
    return pool[seed % len(pool)]


def _voice(note, t, instrument):
    """Generate pitched instruments with evolving partials and no sound samples."""
    phase = (2 * np.pi * 440 * 2 ** ((note - 69) / 12)) * t
    if instrument == "pad":
        voice = 0.52 * np.sin(phase) + 0.29 * np.sin(phase * 1.003) + 0.19 * np.sin(phase * 1.997)
        return voice * np.sin(np.pi * (t / t[-1]) ** 0.67) ** 2
    if instrument == "pluck":
        strike = np.sin(phase + 1.25 * np.exp(-14 * t) * np.sin(phase * 2.006))
        return (strike + 0.22 * np.sin(phase * 2.01) * np.exp(-4 * t)) * np.exp(-4.5 * t)
    return (np.sin(phase) + 0.4 * np.sin(2 * phase) + 0.16 * np.sin(3 * phase)) * np.exp(-2.7 * t)


def instrumental(title, samples, accents=()):
    """Score an eight-bar loop with release tails wrapped across the seam."""
    if not 0 < samples < 60 * RATE:
        raise ValueError("invalid score duration")
    bpm, _mood, progression, motif = SCORES[title]
    beat = 60 / bpm
    loop = np.zeros(round(32 * beat * SYNTH_RATE))
    rng = np.random.default_rng(bpm)
    slow = bpm < 100

    def play(position, note, length, volume, instrument):
        start = round(position * beat * SYNTH_RATE)
        t = np.arange(round(length * beat * SYNTH_RATE)) / SYNTH_RATE
        if instrument == "kick":
            sound = np.sin(2 * np.pi * (58 * t + 2.3 * (1 - np.exp(-45 * t)))) * np.exp(-15 * t)
        elif instrument == "brush":
            sound = np.diff(rng.normal(size=len(t) + 1)) * np.exp(-44 * t)
        else:
            sound = _voice(note, t, instrument)
        # Prevent clicks, including at wrapped note boundaries.
        sound *= volume * np.minimum(1, t * 175) * np.minimum(1, (t[-1] - t) * 25)
        head = min(len(t), len(loop) - start)
        loop[start : start + head] += sound[:head]
        loop[: len(t) - head] += sound[head:]

    phrases = [p.split() for p in motif.split("/")]
    for bar in range(8):
        offset = bar * 4
        chord = HARMONY[progression[bar % 4]]
        for index, note in enumerate(chord):
            play(offset + 0.03 * index, note, 5, 0.26, "pad")
        for when, pitch in [(0, chord[0] - 12), (2.5, chord[2] - 12)]:
            play(offset + when, pitch, 1.5, 0.52 if not when else 0.30, "bass")
        play(offset, chord[0], 0.55, 0.39 if slow else 0.49, "kick")
        if not slow or bar % 2:
            play(offset + 2, chord[0], 0.5, 0.34, "kick")
        if bar % 4 != 3:
            for i in range(4):
                play(offset + 0.53 + i, 0, 0.25, 0.045 if slow else 0.071, "brush")
        # Leave space after each melodic phrase. The third and fourth bars
        # answer on chord tones, with a quieter second half.
        if bar % 4 < 2:
            for i, note in enumerate(phrases[bar % 2]):
                if note != ".":
                    play(
                        offset + i * 0.5 + 0.015 * (i % 2),
                        int(note),
                        1.6,
                        0.27 if bar < 4 else 0.22,
                        "pluck",
                    )
        else:
            for i, j in enumerate((1, 2, 3, 2) if bar % 4 == 2 else (3, 2, 1, 0)):
                play(offset + i * 0.75, chord[j] + 12, 1.7, 0.19, "pluck")
        if 3 < bar < 7:
            play(offset + 1.75, chord[3], 2, 0.14, "pluck")
    dry = loop.copy()
    for seconds, amount in (
        (0.071, 0.11),
        (0.153, 0.095),
        (0.75 * beat, 0.145),
        (1.5 * beat, 0.064),
    ):
        loop += amount * np.roll(dry, round(seconds * SYNTH_RATE))
    track = np.resize(loop, math.ceil(samples / 2))
    # Optional quiet two-note reveal cues use the same instrument and key.
    if len(accents) > 2 or any(not 0 <= x < samples / RATE for x in accents):
        raise ValueError("invalid reveal cue(s)")
    for pos in accents:
        cue = HARMONY[progression[int(pos / beat // 4) % 4]]
        for i in range(2):
            start = round((pos + 0.08 * i) * SYNTH_RATE)
            end = min(len(track), start + SYNTH_RATE)
            if end - start > 1:
                t = np.arange(end - start) / SYNTH_RATE
                track[start:end] += (
                    0.25 * _voice(cue[1 + i] + 24, t, "pluck") * np.minimum(1, t * 200)
                )
    return resample_poly(track, 2, 1)[:samples]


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


def mix(wav_path: Path, out: Path, topic: dict, *, accent_seconds=()):
    """Keep the approved aligned master immutable. Write a mix and isolated post-fader stem."""
    clean = readwav(wav_path).astype(float) / 32768
    if not RATE // 2 <= len(clean) < 60 * RATE:
        raise ValueError("invalid mix length")
    out.mkdir(parents=True, exist_ok=True)
    title = select_score(topic)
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
        credit=f"Music — {title}, original ContentMaker instrumental.",
        source="scripts/soundtrack.py",
        source_sha256=sha(Path(__file__)),
        composition_sha256=digest(SCORES[title]),
        license="Original project score. Source code under MIT (pyproject.toml).",
        rights="Synthesized locally from the project score. No third-party samples, downloads or outside synchronization license required.",
        bpm=SCORES[title][0],
        mood=SCORES[title][1],
        loop_seconds=32 * 60 / SCORES[title][0],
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
