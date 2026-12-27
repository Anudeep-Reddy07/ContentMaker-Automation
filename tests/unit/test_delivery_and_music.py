"""Delivery and instrumental mix checks without model or network downloads."""

import json
import subprocess

import numpy as np
import pytest

from scripts.run_phase4 import RATE, delivery_plan, pcm16, readwav, speak, wav
from scripts.soundtrack import SCORES, _envelope, inspect_mix, instrumental, mix, select_score


def test_delivery_preserves_words_and_uses_sentence_pauses():
    segments = [
        dict(segment_id="S1", text="Can you see it?"),
        dict(segment_id="S2", text="Take a look. But watch the tail!"),
        dict(segment_id="S3", text="That's how the story ends."),
    ]
    plans = delivery_plan(
        segments, 1, 0.16, [dict(segment_id="S2", tokens=["the", "tail!"], emphasis_indices=[1])]
    )
    cues = [c for p in plans for c in p["cues"]]
    assert [c["intent"] for c in cues] == ["curious hook", "setup", "reveal", "deliberate closing"]
    assert cues[2]["emphasis"] == ["tail!"]
    assert cues[0]["speed"] > cues[2]["speed"]
    assert cues[0]["pause_ms"] > cues[1]["pause_ms"]
    assert cues[-1]["pause_ms"] == 0
    assert " ".join(c["text"] for c in cues) == " ".join(s["text"] for s in segments)

    class Synth:
        def create(self, text, voice, speed, lang):
            assert text in ["Take a look.", "But watch the tail!"]
            assert voice == "af_kore" and lang == "en-us"
            return np.ones(3000) * 1.1, 24000

    pcm, pause = speak(Synth(), "af_kore", plans[1]["cues"])
    assert len(pcm) == 6000 + 24 * cues[1]["pause_ms"]
    assert 0 < np.max(pcm) < 32767
    assert pause == 24 * cues[2]["pause_ms"]


def test_score_is_continuous_across_repeat_and_cues_are_bounded():
    theme = select_score(dict(primary_subject="A reef", category="Nature"))
    assert theme in {"Below the Line", "Light Through Ice"}
    length = SCORES[theme]["duration"] * RATE - RATE
    track = instrumental(theme, length + RATE + 100)
    assert np.allclose(track[RATE : RATE + 100], track[-100:])
    assert abs(track[length - 1] - track[length]) < 0.15
    assert np.std(track) > 0.01
    with pytest.raises(ValueError, match="cue"):
        instrumental(theme, RATE, [1.25])


def test_ducking_recovers_during_pauses():
    samples = np.zeros(2 * RATE)
    samples[:RATE] = 0.125
    gain, speech = _envelope(samples)
    assert speech[0] and not speech[-1]
    assert gain[0] == pytest.approx(1) and gain[-1] > 1.5
    assert np.max(np.abs(np.diff(gain))) < 0.001


def test_aac_mix_contains_both_stems_and_rejects_missing_music(tmp_path):
    clean = tmp_path / "voice.wav"
    t = np.arange(RATE * 4) / RATE
    waveform = 0.22 * np.sin(2 * np.pi * 185 * t) + 0.1 * np.sin(2 * np.pi * 521 * t)
    waveform[(t >= 1.5) & (t < 2)] = 0
    wav(clean, pcm16(waveform), RATE)
    original = clean.read_bytes()
    master, manifest = mix(clean, tmp_path, dict(category="Space"), accent_seconds=[2.75])
    assert clean.read_bytes() == original
    assert manifest["credit"] and manifest["license"]
    assert manifest == json.loads((tmp_path / "music_manifest.json").read_text())
    assert len(readwav(master)) == len(readwav(clean))
    assert 16 <= manifest["speech_over_music_db"] <= 24
    encoded = tmp_path / "test.m4a"

    def encode(path):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(path),
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                str(encoded),
            ],
            check=True,
        )

    encode(master)
    report = inspect_mix(encoded, clean, master)
    assert report["music_windows"] == 4
    assert report["true_peak_dbtp"] <= -1 and -16 <= report["lufs"] <= -14
    encode(clean)
    with pytest.raises(ValueError, match="absent"):
        inspect_mix(encoded, clean, master)
    (tmp_path / "music.wav").write_bytes(original)
    with pytest.raises(ValueError, match="identity"):
        inspect_mix(encoded, clean, master)


def test_music_cues_start_in_a_sustained_phrase():
    from scripts.soundtrack import recording

    for name, meta in SCORES.items():
        if meta["mood"] == "transition":
            continue
        track = recording(name)
        # A long, sparse pickup used to drop below codec noise during the hook.
        assert np.std(track[: RATE * 4]) > 0.4 * np.std(track), name
        assert np.std(track[RATE * 7 : RATE * 9]) > 0.28 * np.std(track), name


def test_score_rotation_uses_last_other_ready_edit_only():
    from database.connection import Database
    from scripts.run_phase5 import previous_score
    from tests.unit.test_storytelling import package
    from topics.models import Topic
    from topics.store import Store

    animal = dict(primary_subject="monkey", category="Animals")
    assert select_score(animal) == "Little Steps"
    with Database(None) as db:
        topic = Topic.model_validate(package()["topic"])
        Store(db).save(topic)
        assert previous_score(db, "other") is None

        def write_status(status):
            with db.cursor() as cur:
                cur.execute(
                    "INSERT OR REPLACE INTO production_status VALUES (?,?,?)",
                    (
                        topic.topic_id,
                        "script_ready",
                        json.dumps(
                            dict(video=dict(status=status, run_id="10", soundtrack="Little Steps"))
                        ),
                    ),
                )

        write_status("video_ready")
        assert previous_score(db, topic.topic_id) is None
        assert select_score(animal, previous_score(db, "other")) != "Little Steps"
        write_status("video_deferred")
        assert previous_score(db, "other") is None
