"""CPU narration and acoustically measured subtitle timing for approved scripts."""

import argparse
import hashlib
import html
import json
import re
import resource
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from core.config import load_config
from core.review import POLICY
from database.connection import Database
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


def key(word):
    return re.sub(r"[^\w]", "", word.casefold())


def spoken(text):
    return re.sub(r"\bE\b", "ee", text).replace("’", "'")


def align(displays, recognized, offset, limit, segment):
    # A recognizer can tokenize a possessive differently. Merge only when the
    # concatenated observed spelling exactly matches one canonical token.
    alternatives = {
        "dont": ("do", "not"),
        "doesnt": ("does", "not"),
        "isnt": ("is", "not"),
        "cant": ("can", "not"),
        "100": ("one", "hundred"),
    }
    sentence = " ".join(key(w) for w in displays)
    merged = []
    j = 0
    for display in displays:
        if j >= len(recognized):
            break
        word, a, b, conf = recognized[j]
        j += 1
        pair = alternatives.get(key(display))
        if pair and j < len(recognized) and (key(word), key(recognized[j][0])) == pair:
            following, _, b, prob = recognized[j]
            word += " " + following
            conf = min(conf, prob)
            j += 1
        while (
            key(word)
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
        if key(label) not in {key(display), key(spoken(display))}:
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
                or ("'" not in display.replace("’", "'") and not display.isdigit())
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


def run(args, p, db, out):
    from faster_whisper import WhisperModel
    from huggingface_hub import snapshot_download
    from kokoro_onnx import Kokoro
    from scipy.signal import resample_poly

    check_handoff(p, db)
    if args.voice not in {"af_heart", "af_bella"} or not 0.8 <= args.speed <= 1.2:
        raise ValueError("unsupported voice/speed")
    if not 0 <= args.pause <= 0.8 or len(p["script"]["segments"]) > 12:
        raise ValueError("segment limits")
    write(out / "input_production_package.json", p)
    (out / "canonical_narration.txt").write_text(p["narration"])
    (out / "spoken_narration.txt").write_text(spoken(p["narration"]))
    model = Path("models/audio")
    model_id = dict(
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
        tts = Kokoro(str(model / "kokoro-v1.0.onnx"), str(model / "voices-v1.0.bin"))
        for i, s in enumerate(p["script"]["segments"]):
            raw, sr = tts.create(
                spoken(s["text"]), voice=args.voice, speed=args.speed, lang="en-us"
            )
            raw = np.asarray(raw)
            if not np.isfinite(raw).all() or sr != 24000:
                raise ValueError("invalid TTS samples")
            active = np.flatnonzero(abs(raw) > 0.001)
            raw = raw[max(0, active[0] - 480) : active[-1] + 481]
            raw[:48] *= np.linspace(0, 1, 48)
            raw[-48:] *= np.linspace(1, 0, 48)
            pcm = np.rint(np.clip(raw, -1, 1) * 32767).astype("<i2")
            pause = round(args.pause * sr) if i + 1 < len(p["script"]["segments"]) else 0
            chunks.extend([pcm, np.zeros(pause, dtype="<i2")])
            n = (len(pcm) + pause) * 2
            segments.append(
                dict(
                    segment_id=s["segment_id"],
                    canonical=s["text"],
                    spoken=spoken(s["text"]),
                    start_sample=cursor,
                    end_sample=cursor + n,
                    speech_samples=len(pcm) * 2,
                    pause_samples=pause * 2,
                    source_pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
                )
            )
            cursor += n
        del tts
        if cursor >= 60 * RATE:
            raise ValueError("duration exceeds hard limit")
        wav(out / "source.wav", np.concatenate(chunks), 24000)

        def ff(*params):
            return subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-hide_banner",
                    "-i",
                    str(out / "source.wav"),
                    *params,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=90,
            )

        measured = json.loads(
            ff("-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-")
            .stderr.split("{")[-1]
            .join(["{", ""])
            .strip()
        )
        gain = min(-16 - float(measured["input_i"]), -1.5 - float(measured["input_tp"]))
        ff("-af", f"volume={gain}dB", "-ar", str(RATE), "-ac", "1", str(out / "narration.wav"))
        samples = readwav(out / "narration.wav")
        peak = int(np.max(abs(samples.astype(float))))
        if len(samples) != cursor or not 100 < peak < 32767:
            raise ValueError("master sample count or peak invalid")
        write(out / "audio_segments.json", segments)
        write(
            out / "audio_quality_report.json",
            dict(
                input_lufs=measured["input_i"], applied_gain_db=gain, peak_pcm=peak, samples=cursor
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
    (out / "execution.log").write_text(
        "Reused verified master\n" if restored else "Synthesized and verified master\n"
    )
    asr = WhisperModel(
        snapshot_download("Systran/faster-whisper-small.en", revision=ASR_REV),
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
    )
    words = []
    for s in segments:
        pcm = samples[s["start_sample"] : s["start_sample"] + s["speech_samples"]]
        acoustic = resample_poly(pcm.astype(np.float32) / 32768, 1, 3)
        vocabulary = sorted(set(re.findall(r"\b[A-Za-z]{9,}\b", s["canonical"])))
        for attempt in range(3):
            hypotheses, _ = asr.transcribe(
                acoustic,
                language="en",
                word_timestamps=True,
                condition_on_previous_text=False,
                beam_size=5,
                initial_prompt=(
                    "Vocabulary: "
                    + (
                        p["brief"]["topic"]["primary_subject"]
                        if attempt == 1
                        else ", ".join(vocabulary)
                    )
                    + "."
                )
                if attempt
                else None,
            )
            recognized = [
                (w.word.strip(), w.start, w.end, w.probability)
                for hyp in hypotheses
                for w in hyp.words
            ]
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
                if attempt == 2 or (attempt == 1 and not vocabulary):
                    raise
        for word in matched:
            word["vocabulary_prompt_used"] = bool(attempt)
        words.extend(matched)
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
    parser.add_argument("--voice", default="af_heart")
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
