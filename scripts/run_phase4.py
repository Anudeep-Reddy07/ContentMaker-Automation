"""CPU narration and acoustically measured subtitle timing for approved scripts."""

import argparse
import hashlib
import html
import json
import math
import re
import resource
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from core.config import load_config
from core.review import POLICY, require_duration
from database.connection import Database
from storytelling.grounding import INTEGER, SMALL, TENS, expand_integers, spoken_integer
from storytelling.integrity import check_handoff, digest

RATE = 48000
ASR_REV = "d1d751a5f8271d482d14ca55d9e2deeebbae577f"


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def readwav(path):
    with wave.open(str(path)) as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, RATE):
            raise ValueError("invalid master WAV format")
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")


def wav(path, samples, rate):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(np.asarray(samples, dtype="<i2").tobytes())


def meter(path):
    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-vn",
            "-af",
            "loudnorm=I=-15.3:TP=-1.5:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        check=True,
        timeout=90,
        text=True,
    )
    data = json.loads(result.stderr[result.stderr.rfind("{") : result.stderr.rfind("}") + 1])
    lufs, peak = float(data["input_i"]), float(data["input_tp"])
    if not math.isfinite(lufs) or not math.isfinite(peak):
        raise ValueError("unmeasurable audio")
    return dict(lufs=lufs, true_peak_dbtp=peak)


def limit_peaks(signal):
    # Symmetric sample lookahead. Smooth the peak envelope without delaying
    # the audio. The gain ramp is always inside the maximum's support.
    peaks = maximum_filter1d(np.abs(signal), size=RATE // 40)
    gain = uniform_filter1d(0.76 / np.maximum(0.76, peaks), size=RATE // 80)
    return gain


def pcm16(data):
    if not np.isfinite(data).all() or np.max(np.abs(data)) >= 1:
        raise ValueError("invalid or clipped mix")
    return np.rint(data * 32767).astype("<i2")


def key(word):
    return re.sub(r"[^\w]", "", word.casefold())


def spoken(text):
    # espeak US drops the second syllable of /ˈmɪŋki/. A delivery spelling
    # changes the PCM cache key without changing the transcript or subtitles.
    text = re.sub(r"\bminke\b", "minky", text, flags=re.I)
    return expand_integers(re.sub(r"\bE\b", "ee", text).replace("’", "'"))


def alignment_vocabulary(text):
    """Give a retry names like 'Weddell Sea', never the whole transcript."""
    names = re.findall(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+){1,3}\b", text)
    terms = re.findall(r"\b[A-Za-z]{9,}\b", text)
    respelled = [w for w in re.findall(r"\b[a-zA-Z]{3,}\b", text) if spoken(w) != w]
    return list(dict.fromkeys(k for k in [*respelled, *names, *terms] if k != text.strip(".,?!")))[
        :8
    ]


def realign_after_pause(acoustic, recognized, asr):
    """Remeasure a collapsed ASR interval after an audible clause break.

    Only a matching second decode can supply timestamps. Never divide up a
    gap by word count or move another boundary to make room for a token.
    """
    collapsed = [i for i, (_, a, b, _) in enumerate(recognized) if a == b]
    if len(collapsed) != 1 or not collapsed[0]:
        return recognized
    i = collapsed[0]
    rate, hop = 16000, 160
    begin = round(recognized[i - 1][2] * rate)
    end = round(recognized[i][2] * rate)
    if not 0 <= begin < end <= len(acoustic) or not rate * 0.18 <= end - begin <= rate * 2:
        return recognized
    blocks = acoustic[begin : begin + (end - begin) // hop * hop].reshape(-1, hop)
    energy = np.sqrt(np.mean(blocks**2, axis=1))
    # Six quiet 10 ms windows and sustained speech before the collapsed end.
    for j in range(6, len(blocks) - 7):
        if energy[j - 6 : j].max() < 0.006 and np.count_nonzero(energy[j : j + 8] > 0.012) >= 5:
            break
    else:
        return recognized
    cut = begin + (j - 1) * hop
    hypotheses, _ = asr.transcribe(
        acoustic[cut:],
        language="en",
        word_timestamps=True,
        condition_on_previous_text=False,
        beam_size=5,
    )
    tail = [
        (w.word.strip(), w.start + cut / rate, w.end + cut / rate, w.probability)
        for hyp in hypotheses
        for w in hyp.words
    ]
    if (
        [key(t[0]) for t in tail] != [key(t[0]) for t in recognized[i:]]
        or min(t[3] for t in tail) < 0.6
        or abs(tail[0][2] - end / rate) > 0.25
    ):
        return recognized
    return recognized[:i] + tail


def align(displays, recognized, offset, limit, segment):
    # A recognizer can tokenize a possessive differently. Merge only when the
    # concatenated observed spelling exactly matches one canonical token.
    alternatives = {
        "dont": ("do", "not"),
        "doesnt": ("does", "not"),
        "isnt": ("is", "not"),
        "cant": ("can", "not"),
    }
    sentence = " ".join(key(w) for w in displays)
    merged = []
    j = 0
    for display in displays:
        # Whisper may return "1991" as one word or report several words.
        # Keep a single caption with exactly the observed outer boundaries.
        # Never interpolate artificial per-syllable timestamps.
        if number := INTEGER.match(display):
            alternatives[key(display)] = tuple(spoken_integer(number[0]).split())
        if j >= len(recognized):
            break
        word, a, b, conf = recognized[j]
        j += 1
        # Some Whisper decodes return a thousands separator as the start
        # of the following word. Rejoin only a complete, exact integer.
        if number and re.fullmatch(r"\d{1,3}", word):
            while j < len(recognized) and re.fullmatch(r",\d{3}[.!?,]?", recognized[j][0]):
                following, _, b, prob = recognized[j]
                word += following
                conf = min(conf, prob)
                j += 1
        pair = alternatives.get(key(display))
        if pair and (key(word), *(key(w[0]) for w in recognized[j : j + len(pair) - 1])) == pair:
            for _ in pair[1:]:
                following, _, b, prob = recognized[j]
                word += " " + following
                conf = min(conf, prob)
                j += 1
        while (
            not number
            and key(word)
            and key(display).startswith(key(word))
            and key(word) != key(display)
            and j < len(recognized)
        ):
            following, _, end, prob = recognized[j]
            if not key(display).startswith(key(word + following)):
                break
            word += following
            b = end
            conf = min(conf, prob)
            j += 1
        merged.append((word, a, b, conf))
    recognized = merged + recognized[j:]
    if len(displays) != len(recognized):
        raise ValueError(f"{segment}: word count mismatch: {recognized}")
    result = []
    for i, (display, (label, start, end, confidence)) in enumerate(
        zip(displays, recognized, strict=True)
    ):
        warnings = []
        if any(c.isdigit() for c in label) and not INTEGER.match(label):
            raise ValueError(f"{segment}: invalid numerical recognition {label!r}")
        valid = {key(display), key(spoken(display))}
        if key(display) in SMALL or key(display) in TENS:
            valid.add(str(SMALL.get(key(display), TENS.get(key(display)))))
        if key(label) not in valid:
            alias = any(
                {key(display), key(label)} == {x, y}
                and (f"{x} or {y}" in sentence or f"{y} or {x}" in sentence)
                for x, y in POLICY.spellings
            )
            surrounding = [
                r[3] for n, r in enumerate(recognized) if n != i and key(r[0]) == key(displays[n])
            ]
            strong_context = (
                len(surrounding) >= POLICY.min_context_words
                and len(surrounding) == len(displays) - 1
                and float(np.median(surrounding)) >= POLICY.context_confidence
            )
            if alias and (confidence >= POLICY.vocabulary_confidence or strong_context):
                warnings.append("Review scientific spelling by ear")
            elif (
                key(label) != "".join(alternatives.get(key(display), ()))
                or not key(label)
                or ("'" not in display.replace("’", "'") and not INTEGER.match(display))
            ):
                raise ValueError(f"{segment}: {display!r} transcribed as {label!r}")
        a, b = round(start * RATE), round(end * RATE)
        if result and a < result[-1]["end_sample"] - offset:
            boundary = result[-1]["end_sample"] - offset
            if boundary - a > RATE * POLICY.timestamp_overlap_ms / 1000:
                raise ValueError("word overlap")
            a = boundary
            warnings.append("Adjusted minor ASR overlap")
        if not 0 <= a < b <= limit or b - a > 3 * RATE:
            raise ValueError("invalid acoustic interval")
        result.append(
            dict(
                token_id=f"{segment}:{i}",
                segment_id=segment,
                display=display,
                spoken=spoken(display),
                recognized=label,
                start_sample=offset + a,
                end_sample=offset + b,
                start=(offset + a) / RATE,
                end=(offset + b) / RATE,
                confidence=confidence,
                warnings=warnings,
                method="faster-whisper small.en int8 word timestamp",
                audio="narration.wav",
            )
        )
    return result


def align_master(samples, segments, asr, subject, out):
    from scipy.signal import resample_poly

    words = []
    for i, s in enumerate(segments):
        pcm = samples[s["start_sample"] : s["start_sample"] + s["speech_samples"]]
        acoustic = resample_poly(pcm.astype(np.float32) / 32768, 1, 3)
        vocabulary = alignment_vocabulary(s["canonical"])
        prompts = [None, subject]
        if vocabulary:
            prompts.append(", ".join(vocabulary))
        # A short phrase alone can give the right sounds but the wrong words.
        # Add at most two following sentences to the acoustic context. Start at
        # the exact same sample, without prompting with any approved wording.
        trials = [(prompt, 0) for prompt in prompts]
        for count, other in enumerate(segments[i + 1 : i + 3], 1):
            stop = other["start_sample"] + other["speech_samples"]
            if stop - s["start_sample"] <= 20 * RATE:
                trials.append((None, count))
        for attempt, (prompt, following) in enumerate(trials):
            if following:
                other = segments[i + following]
                pcm = samples[s["start_sample"] : other["start_sample"] + other["speech_samples"]]
                acoustic = resample_poly(pcm.astype(np.float32) / 32768, 1, 3)
            hypotheses, _ = asr.transcribe(
                acoustic,
                language="en",
                word_timestamps=True,
                condition_on_previous_text=False,
                beam_size=5,
                initial_prompt=f"Vocabulary: {prompt}." if prompt else None,
            )
            recognized = [
                (w.word.strip(), w.start, w.end, w.probability)
                for hyp in hypotheses
                for w in hyp.words
            ]
            if following:
                # Only discard the next sentence. A word spanning the boundary
                # must still fail the same timing checks as an isolated decode.
                boundary = (s["speech_samples"] + s["pause_samples"] / 2) / RATE
                recognized = [word for word in recognized if word[1] < boundary]
            original = recognized
            if attempt == 0:
                recognized = realign_after_pause(acoustic, original, asr)
                if recognized is not original:
                    write(out / f"recognition-{s['segment_id']}-before-realignment.json", original)
            try:
                matched = align(
                    s["canonical"].split(),
                    recognized,
                    s["start_sample"],
                    s["speech_samples"],
                    s["segment_id"],
                )
                break
            except ValueError:
                write(out / f"recognition-{s['segment_id']}-{attempt}.json", recognized)
                if attempt + 1 == len(trials):
                    raise
        for word in matched:
            word["vocabulary_prompt_used"] = bool(prompt)
            if following:
                word["method"] += f" with {following} following segment(s)"
            if recognized is not original:
                word["method"] += " with acoustic pause re-alignment"
        words.extend(matched)
    return words


def reconcile(p, segments, words):
    by_id = {s["segment_id"]: s for s in segments}
    groups = []
    for g in p["subtitles"]:
        selected = [w for w in words if w["segment_id"] == g["segment_id"]][
            g["start_token"] : g["end_token"]
        ]
        if [w["display"] for w in selected] != g["tokens"]:
            raise ValueError("subtitle coverage mismatch")
        groups.append(
            dict(
                g,
                words=selected,
                start=selected[0]["start"],
                end=selected[-1]["end"],
                timing="audio_aligned",
            )
        )
    scenes = []
    for s in p["scenes"]:
        a, b = by_id[s["segment_ids"][0]]["start_sample"], by_id[s["segment_ids"][-1]]["end_sample"]
        scenes.append(
            dict(s, start=a / RATE, end=b / RATE, duration=(b - a) / RATE, timing="audio_aligned")
        )
    return groups, scenes


def stamp(sec):
    ms = round(sec * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def state(db, topic, record):
    with db.cursor() as c:
        row = c.execute(
            "SELECT payload FROM production_status WHERE topic_id=?", (topic,)
        ).fetchone()
        payload = json.loads(row["payload"])
        payload["audio"] = record
        c.execute(
            "UPDATE production_status SET payload=? WHERE topic_id=?", (json.dumps(payload), topic)
        )


def validate_audio(out, p, db, a):
    check_handoff(p, db)
    samples = readwav(out / "narration.wav")
    if p.get("story_profile"):
        require_duration(len(samples) / RATE)
        if a["duration"] != len(samples) / RATE:
            raise ValueError("master duration mismatch")
    if (
        a["source_digest"] != digest(p)
        or sha(out / "narration.wav") != a["audio_sha256"]
        or len(samples) != a["samples"]
        or not 0 < len(samples) < 60 * RATE
    ):
        raise ValueError("audio identity/duration mismatch")
    if (
        a["schema_version"] != 1
        or a["sample_rate"] != RATE
        or a["claims"] != p["brief"]["claims"]
        or a["media"] != p["brief"]["media"]
    ):
        raise ValueError("audio provenance mismatch")
    expected = 0
    for segment, canonical in zip(a["segments"], p["script"]["segments"], strict=True):
        if (
            segment["canonical"] != canonical["text"]
            or segment["segment_id"] != canonical["segment_id"]
            or segment["start_sample"] != expected
            or segment["speech_samples"] <= 0
            or segment["pause_samples"] < 0
        ):
            raise ValueError("segment continuity mismatch")
        expected += segment["speech_samples"] + segment["pause_samples"]
        if expected != segment["end_sample"]:
            raise ValueError("segment length mismatch")
    if expected != len(samples):
        raise ValueError("timeline drift")
    words = a["words"]
    previous = 0
    if [w["display"] for w in words] != p["narration"].split():
        raise ValueError("transcript mismatch")
    for w in words:
        if not previous <= w["start_sample"] < w["end_sample"] <= len(samples):
            raise ValueError("invalid timestamp")
        previous = w["end_sample"]
    groups, scenes = reconcile(p, a["segments"], words)
    if (
        groups != a["subtitles"]
        or scenes != a["scenes"]
        or scenes[-1]["end"] != len(samples) / RATE
    ):
        raise ValueError("invalid synchronization")


def handoff(out, p, db):
    a = json.loads((out / "audio_production_package.json").read_text())
    validate_audio(out, p, db, a)
    record = json.loads(
        db.query("SELECT payload FROM production_status WHERE topic_id=?", (p["topic_id"],))[0][
            "payload"
        ]
    )["audio"]
    if record.get("status") != "audio_ready" or record.get("seal") != digest(a):
        raise ValueError("stale audio approval")
    return a


DEFAULT_VOICE = "af_kore"
VOICES = {"af_heart", "af_bella", "am_michael", DEFAULT_VOICE}


def delivery_plan(segments, speed, pause, subtitles=()):
    """Keep stage directions outside the spoken text. Each cue ends on punctuation."""
    plans = []
    for i, segment in enumerate(segments):
        accents = {
            key(g["tokens"][index])
            for g in subtitles
            if g["segment_id"] == segment["segment_id"]
            for index in g["emphasis_indices"]
        }
        sentences = re.split(
            r"(?<=[.!?])(?<!\b[A-Z]\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)\s+(?=[A-Z])",
            segment["text"],
        )
        cues = []
        for j, text in enumerate(sentences):
            last = i == len(segments) - 1 and j == len(sentences) - 1
            if i == j == 0:
                intent, factor, gap = "curious hook", 1.055, 1.60
            elif last:
                intent, factor, gap = "deliberate closing", 0.955, 0
            elif text.endswith("?"):
                intent, factor, gap = "anticipation", 0.98, 1.75
            elif re.match(r"(?:but|yet|instead|so|turns out)\b", text, re.I):
                intent, factor, gap = "reveal", 0.945, 1.3
            elif i == 1:
                intent, factor, gap = "setup", 1.01, 1.05
            else:
                intent, factor, gap = "explanation", 0.985, 1.12
            # Separate contrasts with a short breath only at actual clause boundaries.
            wording = re.sub(r"(?<![,;:]) (?=(?:but|yet|instead)\b)", ", ", spoken(text))
            focus = [word for word in text.split() if key(word) in accents]
            if focus and intent == "explanation":
                factor *= 0.98
            cues.append(
                dict(
                    text=wording,
                    emphasis=focus,
                    intent=intent,
                    speed=round(max(0.8, min(1.2, speed * factor)), 3),
                    pause_ms=0 if last else round(min(0.8, pause * gap) * 1000),
                )
            )
        plans.append(dict(segment_id=segment["segment_id"], cues=cues))
    return plans


def speak(tts, voice, cues):
    """Return de-clicked 24 kHz speech and a separate final pause."""
    pieces = []
    for i, cue in enumerate(cues):
        raw, sr = tts.create(cue["text"], voice=voice, speed=cue["speed"], lang="en-us")
        raw = np.asarray(raw)
        if sr != 24000 or raw.ndim != 1 or not np.isfinite(raw).all():
            raise ValueError("invalid TTS samples")
        active = np.flatnonzero(np.abs(raw) > 0.001)
        if not len(active) or active[-1] - active[0] < sr // 10:
            raise ValueError("missing speech")
        raw = raw[max(0, active[0] - 480) : active[-1] + 481].copy()
        raw[:48] *= np.linspace(0, 1, 48)
        raw[-48:] *= np.linspace(1, 0, 48)
        raw *= min(1.0, 0.97 / np.max(np.abs(raw)))
        pieces.append(pcm16(raw))
        pause = cue["pause_ms"] * 24
        if i + 1 < len(cues):
            pieces.append(np.zeros(pause, dtype="<i2"))
    return np.concatenate(pieces), pause


def comparison(tts, out, segments, plans, voice):
    """Short matched-text alternatives for listening, never fed to alignment or rendering."""
    root = out / "voice_samples"
    root.mkdir(exist_ok=True)
    count = (
        2
        if len(segments) > 1 and sum(len(s["canonical"].split()) for s in segments[:2]) <= 22
        else 1
    )
    text = " ".join(s["canonical"] for s in segments[:count])
    cues = [cue for plan in plans[:count] for cue in plan["cues"]]
    baseline = [
        dict(text=spoken(s["canonical"]), speed=1.0, pause_ms=160) for s in segments[:count]
    ]
    alternatives = {}
    for label, selected, instructions in [
        ("baseline", "af_heart", baseline),
        ("delivery", voice, cues),
        ("alternate", "am_michael" if voice != "am_michael" else "af_bella", cues),
    ]:
        clip = root / (label + ".wav")
        if label == "delivery":
            end = segments[count - 1]["end_sample"] - segments[count - 1]["pause_samples"]
            samples = readwav(out / "narration.wav")[:end]
            sample_rate = RATE
        else:
            samples, _ = speak(tts, selected, instructions)
            sample_rate = 24000
        # Level match listening samples only. Keep the aligned production master unchanged.
        wav(clip, samples, sample_rate)
        measured = meter(clip)
        gain = min(-20 - measured["lufs"], -1.5 - measured["true_peak_dbtp"])
        wav(clip, pcm16(samples.astype(float) / 32768 * 10 ** (gain / 20)), sample_rate)
        alternatives[label] = dict(
            voice=selected,
            seconds=len(samples) / sample_rate,
            sha256=sha(clip),
            speeds=[c["speed"] for c in instructions],
            file=clip.name,
        )
    write(
        root / "manifest.json",
        dict(text=text, model="Kokoro v1.0", samples=alternatives, listening="NOT TESTED"),
    )


def reusable_speech(out, model_id):
    """Reuse only a checksum-matched waveform with identical delivery in a recut."""
    path = out / "prior_audio.json"
    pcm = out / "prior_audio.wav"
    if not path.is_file() or not pcm.is_file():
        return {}
    info = json.loads(path.read_text())
    if info["synthesis"] != {k: v for k, v in model_id.items() if k != "delivery_digest"} or info[
        "sha256"
    ] != sha(pcm):
        return {}
    with wave.open(str(pcm)) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (24000, 1, 2):
            return {}
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    reuse = {}
    for s in info["segments"]:
        start = s["start_sample"] // 2
        piece = samples[start : start + s["speech_samples"] // 2]
        if hashlib.sha256(piece.tobytes()).hexdigest() == s["source_pcm_sha256"]:
            reuse[digest(s["delivery"])] = piece
    return reuse


def run(args, p, db, out):
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    from kokoro_onnx import Kokoro
    from scipy.signal import resample_poly

    check_handoff(p, db)
    if args.voice not in VOICES or not 0.8 <= args.speed <= 1.2:
        raise ValueError("unsupported voice/speed")
    if not 0 <= args.pause <= 0.8 or len(p["script"]["segments"]) > 12:
        raise ValueError("segment limits")
    write(out / "input_production_package.json", p)
    (out / "canonical_narration.txt").write_text(p["narration"])
    model = Path("models/audio")
    plans = delivery_plan(p["script"]["segments"], args.speed, args.pause, p["subtitles"])
    wording = [" ".join(cue["text"] for cue in plan["cues"]) for plan in plans]
    (out / "spoken_narration.txt").write_text(" ".join(wording))
    write(out / "delivery_plan.json", plans)
    model_id = dict(
        delivery_revision=2,
        delivery_digest=digest(plans),
        release="model-files-v1.0",
        model=sha(model / "kokoro-v1.0.onnx"),
        voices=sha(model / "voices-v1.0.bin"),
        voice=args.voice,
        speed=args.speed,
        pause=args.pause,
    )
    ident = digest([p["narration"], model_id])
    checkpoint = out / "master-checkpoint.json"
    state(db, p["topic_id"], dict(status="audio_generating", identity=ident))
    restored = False
    if checkpoint.exists() and not args.force:
        cached = json.loads(checkpoint.read_text())
        if (
            cached["identity"] == ident
            and (out / "narration.wav").is_file()
            and (out / "audio_segments.json").is_file()
            and cached["sha256"] == sha(out / "narration.wav")
            and cached["segments_digest"] == sha(out / "audio_segments.json")
        ):
            segments = json.loads((out / "audio_segments.json").read_text())
            samples = readwav(out / "narration.wav")
            cursor = len(samples)
            restored = True
    if not restored:
        segments = []
        chunks = []
        cursor = 0
        reuse = reusable_speech(out, model_id)
        tts = Kokoro(str(model / "kokoro-v1.0.onnx"), str(model / "voices-v1.0.bin"))
        for i, s in enumerate(p["script"]["segments"]):
            cues = plans[i]["cues"]
            pcm = reuse.get(digest(cues))
            reused = pcm is not None
            if reused:
                pause = cues[-1]["pause_ms"] * 24
            else:
                pcm, pause = speak(tts, args.voice, cues)
            chunks.extend([pcm, np.zeros(pause, dtype="<i2")])
            n = (len(pcm) + pause) * 2
            segments.append(
                dict(
                    segment_id=s["segment_id"],
                    canonical=s["text"],
                    delivery=plans[i]["cues"],
                    spoken=wording[i],
                    start_sample=cursor,
                    end_sample=cursor + n,
                    speech_samples=len(pcm) * 2,
                    pause_samples=pause * 2,
                    source_pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
                    reused=reused,
                )
            )
            cursor += n
        wav(out / "source.wav", np.concatenate(chunks), 24000)
        try:
            require_duration(cursor / RATE)
        except ValueError:
            write(
                out / "duration_issue.json",
                dict(
                    source_digest=digest(p),
                    seconds=cursor / RATE,
                    sha256=sha(out / "source.wav"),
                    segments=segments,
                    synthesis={k: v for k, v in model_id.items() if k != "delivery_digest"},
                ),
            )
            raise

        measured = meter(out / "source.wav")
        gain = -16 - measured["lufs"]
        signal = resample_poly(np.concatenate(chunks).astype(float) / 32768, 2, 1) * 10 ** (
            gain / 20
        )
        samples = pcm16(signal * limit_peaks(signal))
        wav(out / "narration.wav", samples, RATE)
        peak = int(np.max(abs(samples.astype(float))))
        if len(samples) != cursor or not 100 < peak < 32767:
            raise ValueError("master sample count or peak invalid")
        write(out / "audio_segments.json", segments)
        write(
            out / "audio_quality_report.json",
            dict(
                input_lufs=measured["lufs"],
                applied_gain_db=gain,
                peak_pcm=peak,
                samples=cursor,
                master=meter(out / "narration.wav"),
            ),
        )
        write(
            checkpoint,
            dict(
                identity=ident,
                sha256=sha(out / "narration.wav"),
                segments_digest=sha(out / "audio_segments.json"),
            ),
        )
    require_duration(cursor / RATE)
    if not restored or not (out / "voice_samples" / "manifest.json").is_file():
        if restored:
            tts = Kokoro(str(model / "kokoro-v1.0.onnx"), str(model / "voices-v1.0.bin"))
        comparison(tts, out, segments, plans, args.voice)
        del tts
    (out / "execution.log").write_text(
        "Reused verified master\n" if restored else "Synthesized and verified master\n"
    )
    asr = WhisperModel(
        snapshot_download(
            "Systran/faster-whisper-small.en",
            revision=ASR_REV,
            allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.*"],
        ),
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
    )
    words = align_master(samples, segments, asr, p["brief"]["topic"]["primary_subject"], out)
    groups, scenes = reconcile(p, segments, words)
    a = dict(
        schema_version=1,
        topic_id=p["topic_id"],
        source_digest=digest(p),
        audio_sha256=sha(out / "narration.wav"),
        sample_rate=RATE,
        samples=cursor,
        duration=cursor / RATE,
        margin=60 - cursor / RATE,
        phase3_estimate_seconds=p["estimated_seconds"],
        inserted_pause_seconds=sum(s["pause_samples"] for s in segments) / RATE,
        spoken_region_seconds=sum(s["speech_samples"] for s in segments) / RATE,
        recovery=dict(
            run_id=args.run_id,
            master="narration.wav",
            regenerate_from="input_production_package.json",
        ),
        voice=model_id,
        alignment_revision=ASR_REV,
        segments=segments,
        words=words,
        subtitles=groups,
        scenes=scenes,
        media=p["brief"]["media"],
        claims=p["brief"]["claims"],
    )
    validate_audio(out, p, db, a)
    for name, data in [
        ("word_alignment", words),
        ("timed_subtitles", groups),
        ("synced_scene_plan", scenes),
        ("audio_production_package", a),
    ]:
        write(out / (name + ".json"), data)
    (out / "subtitles.srt").write_text(
        "\n\n".join(
            f"{i}\n{stamp(g['start'])} --> {stamp(g['end'])}\n{g['text']}"
            for i, g in enumerate(groups, 1)
        )
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(out / "narration.wav"),
            "-codec:a",
            "libmp3lame",
            "-q:a",
            "4",
            str(out / "narration_preview.mp3"),
        ],
        check=True,
        timeout=30,
    )
    (out / "report.html").write_text(
        '<meta charset=utf-8><audio controls src="narration.wav"></audio><p>'
        + html.escape(p["narration"])
        + "</p><pre>"
        + html.escape(
            json.dumps(
                dict(words=words, segments=segments, subtitles=groups, scenes=scenes), indent=2
            )
        )
        + "</pre>"
    )
    state(
        db,
        p["topic_id"],
        dict(
            status="audio_ready",
            seal=digest(a),
            source_digest=digest(p),
            identity=ident,
            run_id=args.run_id,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--pause", type=float, default=0.16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out = Path("outputs/phase4") / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    p = json.loads(args.input.read_text())
    with Database(load_config().database_path) as db:
        check_handoff(p, db)
        try:
            run(args, p, db, out)
            handoff(out, p, db)
        except Exception as exc:
            state(
                db,
                p["topic_id"],
                dict(status="audio_deferred", reason=str(exc), source_digest=digest(p)),
            )
            (out / "execution.log").write_text(str(exc))
            raise
        finally:
            write(
                out / "performance.json",
                dict(
                    seconds=time.monotonic() - started,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                ),
            )


if __name__ == "__main__":
    main()
