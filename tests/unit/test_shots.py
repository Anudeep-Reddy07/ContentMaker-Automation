"""Exercise the production planner with real FFmpeg output and measured source flow."""

import itertools
import json
import subprocess

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from scripts.shots import _movement, beats, cover, named_sources, plan, still_focus


def _asset(kind="image", **kwargs):
    return {
        "media_type": kind,
        "width": 640,
        "height": 360,
        "decision": "accepted",
        "license_status": "verified",
        "attribution_text": "Fixture",
        "final_score": 0.8,
        "subject_status": "verified",
        **kwargs,
    }


def _audio(media, duration=10.07):
    return dict(
        duration=duration,
        media=media,
        scenes=[dict(scene_id="SC1", start=0, end=duration, media_id="M1", claim_ids=["C1"])],
        words=[dict(start=i * 0.39) for i in range(25)],
        subtitles=[dict(start=1.85)],
    )


def _texture():
    rng = np.random.default_rng(85)
    return cv2.GaussianBlur(rng.integers(12, 250, size=(162, 288), dtype=np.uint8), (5, 5), 0.8)


def test_motion_distinguishes_noise_subject_and_global_pan():
    base = _texture()
    noise = np.random.default_rng(17).integers(-2, 3, size=base.shape, dtype=np.int16)
    camera, subject, *_ = _movement(base, (base + noise).astype(np.uint8))
    assert camera < 0.25 and subject < 0.25
    moved = np.roll(base, 3, axis=1)
    camera, subject, *_ = _movement(base, moved)
    assert 2.5 < camera < 3.5 and subject < 0.5
    local = base.copy()
    local[55:115, 120:180] = moved[55:115, 120:180]
    camera, subject, center, _ = _movement(base, local)
    assert camera < 0.5 and subject > 2 and 0.38 < center[0] < 0.65


def test_cover_preserves_shape_and_moves_without_edges():
    image = Image.new("RGB", (640, 360), "#486a82")
    ImageDraw.Draw(image).ellipse((385, 112, 475, 202), fill="yellow")
    focus = still_focus(image)
    assert abs(focus[0] - 430 / 640) < 0.1
    for effect in ["push_in", "pull_out", "track", "diagonal", "reveal", "emphasis"]:
        shot = dict(effect=effect, focus=focus, moving=False)
        crops = [np.asarray(cover(image, (180, 320), shot, t)) for t in (0.0, 0.5, 1.0)]
        assert np.abs(crops[0].astype(float) - crops[-1]).mean() > 1.0
        for crop in crops:
            assert (crop.max(axis=2) > 0).all()
            rows, cols = np.where(crop[:, :, 0] > 200)
            assert abs(int(np.ptp(cols)) - int(np.ptp(rows))) <= 2


def test_single_sentence_cuts_land_on_beats_and_cover_all_frames(tmp_path):
    Image.fromarray(_texture()).save(tmp_path / "still.png")
    audio = _audio({"M1": _asset()}, 20.48)
    shots = plan(audio, {"M1": tmp_path / "still.png"})
    assert len(shots) in range(6, 11) and shots[0]["end_frame"] == 56
    assert max(s["duration"] for s in shots) <= 3.6
    assert all(not s["moving"] and s["claim_ids"] == ["C1"] for s in shots)
    assert {s["effect"] for s in shots} >= {"push_in", "pull_out", "track"}
    assert all(a["end_frame"] == b["start_frame"] for a, b in itertools.pairwise(shots))
    assert shots[0]["start_frame"] == 0 and shots[-1]["end_frame"] == 615
    audio["media"]["M1"]["license_status"] = "unknown"
    with pytest.raises(ValueError, match="unapproved"):
        plan(audio, {"M1": tmp_path / "still.png"})


def test_timed_video_edit_uses_nonoverlapping_motion_and_skips_frozen_clip(tmp_path):
    paths = {
        k: tmp_path / v for k, v in {"M1": "still.png", "M2": "pan.mp4", "M3": "hold.mp4"}.items()
    }
    src = _texture()
    Image.fromarray(src).save(paths["M1"])
    for key, step in [("M2", 1), ("M3", 0)]:
        data = b"".join(np.roll(src, n * step, axis=1).tobytes() for n in range(144))
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "-s",
                "288x162",
                "-r",
                "12",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(paths[key]),
            ],
            input=data,
            check=True,
        )
    clip = _asset(
        "video", clip_window=[1.0, 10.0], analysis_window_start_s=60.0, frame_evidence=[{}, {}, {}]
    )
    audio = _audio({"M1": _asset(), "M2": clip, "M3": clip})
    shots = plan(audio, paths)
    assert json.loads(json.dumps(shots)) == shots
    assert all(s["media_id"] != "M3" for s in shots)
    motion = [s for s in shots if s["moving"]]
    assert 2 <= len(motion) < len(shots)
    assert all(s["motion_type"] == "camera" for s in motion)
    for s in motion:
        assert s["source_start"] == 60 + s["local_start"]
        assert 1 <= s["local_start"] < s["local_start"] + s["duration"] <= 11
    for a, b in itertools.pairwise(sorted(motion, key=lambda s: s["local_start"])):
        assert a["local_start"] + a["duration"] <= b["local_start"]
    # A single short pan should give a long narrative visual breaks in both halves.
    audio = _audio({"M1": _asset(), "M2": clip, "M3": _asset(), "M4": _asset()}, 51)
    paths.update(M3=paths["M1"], M4=paths["M1"])
    shots = plan(audio, paths)
    cuts = [s["start_frame"] / 30 for s in shots if s["moving"]]
    assert cuts[0] < 25 < cuts[-1]


def test_verified_name_must_come_from_source_not_search_or_querystring(tmp_path):
    topic = dict(category="Nature", primary_subject="Victoria Falls")
    media = {
        "M1": _asset(title="Aerial view of Victoria Falls"),
        "M2": _asset(
            title="Waterfall",
            search_query="Victoria Falls",
            source_page_url="https://example.org/cascade?ref=Victoria",
        ),
        "M3": _asset(source_page_url="https://example.org/victoria-falls-stock"),
        "M4": _asset(description="Victoria Falls", context_only="waterfall"),
    }
    assert named_sources(topic, media) == {"M1", "M3"}
    path = tmp_path / "a.png"
    Image.fromarray(_texture()).save(path)
    shots = plan(_audio(media), dict.fromkeys(media, path), topic)
    assert {s["media_id"] for s in shots} == {"M1", "M3"}
    assert list(beats(_audio(media, 2.1))) == [(0, 63)]


def test_spoken_details_can_select_a_verified_action_over_generic_portraits(tmp_path):
    photo = tmp_path / "photo.jpg"
    Image.fromarray(_texture()).save(photo)
    items = {
        "M1": _asset(title="seal in a pool"),
        "M2": _asset(title="a seal on a beach"),
        "M3": _asset(title="An animal spreading its front flippers"),
        "M4": _asset(title="a pup", search_query="front flippers", final_score=1.0),
    }
    a = _audio(items)
    words = ["watch", "how", "those", "front", "flippers", "move", "the", "body"]
    for w, text in zip(a["words"], words, strict=False):
        w["display"] = text
    topic = dict(category="Animals", primary_subject="seal")
    shots = plan(a, dict.fromkeys(items, photo), topic)
    assert shots[0]["media_id"] == "M3"
    assert shots[0]["matched_detail"] == ["flippers", "front"]
    assert shots[0]["depiction"] == "contextual"
    assert all(s["media_id"] != "M4" for s in shots)
    items["M3"]["context_only"] = "environment"
    assert plan(a, dict.fromkeys(items, photo), topic)[0]["media_id"] in ("M1", "M2")


def test_strong_motion_tie_preserves_windows_for_later_shots():
    from scripts.shots import _best, _Scan

    # A slightly stronger instant near the middle can strand two short unusable tails.
    flow = np.array([[1.5, 0, 4.0]] * 21)
    flow[10][0] = 1.9
    scan = _Scan(0, 5.5, np.full((22, 2), 0.5), flow, np.ones(22))
    first = _best(scan, 2.5, [])[1]["local_start"]
    second = _best(scan, 2.5, [(first, first + 2.5)])
    assert second and abs(second[1]["local_start"] - first) >= 2.5


def test_fast_sweeps_in_narrow_crops_use_a_calmer_neighbor():
    from scripts.shots import _best, _Scan

    flow = np.array([[14.0, 0, 10.0]] * 8 + [[2.0, 0, 6.0]] * 8)
    scan = _Scan(0, 4.0, np.full((17, 2), 0.5), flow, np.ones(17))
    assert _best(scan, 2, [])[1]["local_start"] == 0
    scan.crop_width = 80
    assert _best(scan, 2, [])[1]["local_start"] >= 1.75
    assert _best(scan, 2, [(2, 4)]) is None


def test_edit_preserves_a_visual_detail_split_by_word_boundary(tmp_path):
    path = tmp_path / "photo.png"
    Image.fromarray(_texture()).save(path)
    items = {
        "M1": _asset(title="seal portrait"),
        "M2": _asset(title="A seal by the sea"),
        "M3": _asset(title="Animal opening its mouth wide"),
    }
    a = _audio(items)
    a["subtitles"] = [dict(start=1.51, end=2.17, tokens=["mouth", "wide"])]
    a["words"] = [dict(start=t, display=s) for t, s in [(1.51, "mouth"), (1.79, "wide")]]
    shots = plan(a, dict.fromkeys(items, path), dict(category="Animals", primary_subject="seal"))
    assert shots[1]["start_frame"] == 46
    assert shots[1]["media_id"] == "M3"
    assert shots[1]["matched_detail"] == ["mouth", "wide"]


def test_device_focus_tracks_print_detail_and_avoids_competing_app(tmp_path):
    from scripts.run_phase6 import cover_crop

    # A defocused background with a crisp off-centre device on either side.
    im = Image.new("RGB", (900, 600), "#bbac9e")
    data = np.random.default_rng(17).integers(15, 230, (520, 230), dtype=np.uint8)
    im.paste(Image.fromarray(data).convert("RGB"), (70, 40))
    paths = {key: tmp_path / f"{key}.png" for key in ("M1", "M2")}
    im.save(paths["M1"])
    right = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    right.save(paths["M2"])
    media = dict(
        M1=_asset(title="A smartphone displaying ChatApp"),
        M2=_asset(title="A smartphone displaying an app store"),
    )
    for image, side in [(im, 0.205), (right, 0.795)]:
        still, f = cover_crop(image, media["M1"])
        assert abs(f[0] - side) < 0.04 and still.size == (1080, 1920)
        assert np.std(np.asarray(still)[300:900, 400:650]) > 30
    audio = _audio(media, duration=4.6)
    audio["words"][2]["display"] = "ChatApp,"
    shots = plan(audio, paths)
    assert {s["media_id"] for s in shots} == {"M1"}
    assert all(s["display_focus"] for s in shots)
    for s in shots:
        image = np.asarray(cover(im, (180, 320), s, 0.5))
        assert image[100:130].mean() > image[200:225].mean() + 35
    audio["words"][2]["display"] = "Any"
    assert len({s["media_id"] for s in plan(audio, paths)}) == 2


def test_baked_in_borders_removed_before_focus_render_and_thumbnail(tmp_path):
    from scripts.run_phase5 import images
    from scripts.run_phase6 import cover_crop
    from scripts.shots import active_photo

    original = Image.new("RGB", (1024, 680))
    original.paste("orange", (0, 130, 1024, 551))
    path = tmp_path / "matte.jpg"
    original.save(path)
    shot = plan(_audio({"M1": _asset()}, 1.8), {"M1": path})[0]
    assert shot["source_matte_removed"]
    still = next(images(path, "image", 1))
    for frame in (cover(still, (180, 320), shot, 0), cover_crop(original)[0]):
        assert np.asarray(frame)[:, :, 0].min() > 230  # allow JPEG edge ringing
    original.paste("blue", (0, 0, 1024, 131))
    assert active_photo(original) is original
