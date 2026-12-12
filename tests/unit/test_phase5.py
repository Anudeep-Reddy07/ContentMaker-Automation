import pytest
from PIL import Image

from scripts.run_phase5 import frame, intervals, media_path, sha, visual


def group(words):
    return {"words": words}


def audio(*groups):
    return {"subtitles": list(groups), "words": [w for g in groups for w in g["words"]]}


def test_frame_absolute_quantization():
    assert frame(0) == 0
    assert frame(2.19283333) == 66
    assert frame(8.04725) == 242
    a = audio(
        group([dict(display="Moon", start=0, end=0.1), dict(display="ring", start=0.1, end=0.2)])
    )
    result = intervals(a)
    assert [result[i][1] for i in result] == [0, 0, 0, 1, 1, 1]
    a["words"].pop()
    with pytest.raises(ValueError, match="coverage"):
        intervals(a)


@pytest.mark.parametrize("second", [(0.05, 0.2), (0.11, 0.12)])
def test_inconsistent_caption_intervals(second):
    a = audio(
        group(
            [dict(display="a", start=0, end=0.1), dict(display="b", start=second[0], end=second[1])]
        )
    )
    with pytest.raises(ValueError):
        intervals(a)


def test_media_integrity(tmp_path):
    asset = tmp_path / "asset"
    asset.write_bytes(b"original")
    m = dict(
        license_status="verified",
        decision="accepted",
        attribution_text="Artist",
        artifact_path="asset",
        content_sha256=sha(asset),
        candidate_id="A",
    )
    assert media_path(tmp_path, m) == asset
    asset.write_bytes(b"altered")
    with pytest.raises(ValueError, match="altered"):
        media_path(tmp_path, m)
    m["license_status"] = "unknown"
    with pytest.raises(ValueError, match="approval"):
        media_path(tmp_path, m)


@pytest.mark.parametrize(
    "preset", ["push_in", "pull_out", "pan_horizontal", "pan_vertical", "none"]
)
def test_contained_motion_preserves_source_rectangle(preset):
    result = visual(
        Image.new("RGB", (180, 90), "white"),
        (100, 180),
        dict(preset=preset, max_scale=10, pan_fraction=1),
        1,
        Image.new("RGB", (100, 180)),
    )
    x, y, r, b = result.getbbox()
    assert 0 <= x < r <= 100 and 0 < y < b < 180
    assert abs((r - x) / (b - y) - 2) < 0.05
