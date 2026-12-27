import pytest
from PIL import Image

from scripts.run_phase6 import editorial, exclude_published, metadata, plate, rights


def fixture():
    segments = [
        dict(text="Some birds of prey may hunt together.", claim_ids=["C1"], factual=True)
    ] * 3
    return dict(
        brief=dict(
            topic=dict(primary_subject="Birds of prey", category="Animals"),
            claims={
                "C1": {
                    "supporting": [
                        dict(
                            url="https://example.org/evidence",
                            excerpt="Some birds of prey may hunt together.",
                        )
                    ]
                }
            },
        ),
        script=dict(segments=segments),
        estimated_seconds=10,
        narration=segments[0]["text"],
    )


def test_metadata_preserves_qualifiers_and_citations():
    p = fixture()
    m = metadata(p, {})
    assert m["title"] == "Some birds of prey may hunt together"
    assert m["description"].startswith(p["narration"])
    assert m["hashtags"] == ["#Birdsofprey", "#Animals"]
    assert m["sources"][0] in m["description"]
    assert m["made_for_kids"] is None
    assert editorial(p)["score"] < 60
    p["narration"] = "é" * 2600
    with pytest.raises(ValueError, match="constraints"):
        metadata(p, {})


def test_rights_reject_missing_link():
    with pytest.raises(ValueError, match="URL"):
        rights(
            dict(
                license_status="verified",
                license_name="CC BY 2.0",
                license_url=None,
                creator="A",
                source_page_url="https://example.org/art",
                attribution_text="A",
            )
        )


def test_actual_thumbnail_size_and_invalid_input(tmp_path):
    path = tmp_path / "photo.png"
    Image.new("RGB", (500, 300), "#245555").save(path)
    cover = tmp_path / "cover.jpg"
    plate(path, "Two words", 0, cover)
    with Image.open(cover) as im:
        assert im.size == (1080, 1920)
    with pytest.raises(ValueError, match="safe area"):
        plate(path, "Unbroken" * 100, 1, cover)
    Image.new("RGB", (32, 32)).save(path)
    with pytest.raises(ValueError, match="too small"):
        plate(path, "Small", 2, cover)


def test_protect_published_alias():
    class State:
        def query(self, _):
            return [
                dict(
                    topic_id="another",
                    status="pending",
                    state="published",
                    payload='{"video":{"sha256":"abc"}}',
                )
            ]

    with pytest.raises(ValueError, match="already published"):
        exclude_published(State(), "topic", "abc")
    exclude_published(State(), "topic", "def")


def test_reviewed_question_and_abrupt_payoff():
    p = fixture()
    p["script"]["segments"][0] = dict(
        text="How do birds of prey hunt?", claim_ids=["C1"], factual=False
    )
    assert metadata(p, {}, reviewed_hook=True)["title"] == "How do birds of prey hunt?"
    assert metadata(p, {})["title"] != "How do birds of prey hunt?"
    p["script"]["segments"][-1] = dict(text="Some live near water.", claim_ids=["C2"], factual=True)
    assert editorial(p)["score"] < 80


def test_short_cover_uses_reviewed_title_when_question_exceeds_mobile_width():
    from scripts.run_phase6 import cover_labels

    p = fixture()
    p["script"]["title"] = "Hunting Together?"
    p["script"]["segments"][0]["text"] = "Why might some of these birds of prey hunt together?"
    meta = {"title": p["script"]["segments"][0]["text"]}
    p["full_review"] = {"decisions": [{"assertion_id": "title", "supported": False}]}
    assert cover_labels(p, meta) == ["Birds of prey"]
    p["full_review"]["decisions"][0]["supported"] = True
    assert cover_labels(p, meta) == ["Hunting Together?", "Birds of prey"]


def test_review_page_is_offline_mobile_safe_and_does_not_change_the_package(tmp_path):
    import json

    from scripts.production_report import write_review

    data = dict(
        thumbnail="thumbnail-2.jpg",
        metadata=dict(
            title="<script>bad()</script>", description="https://example.org/" + ("a" * 160)
        ),
        technical={},
        factual_audit={},
        editorial={"score": 75},
        human_review={"status": "NOT TESTED"},
        status="review_required",
    )
    path = tmp_path / "publishing_package.json"
    path.write_text(json.dumps(data))
    before = path.read_bytes()
    write_review(tmp_path)
    (tmp_path / "narration.txt").write_text("<em>listen</em>")
    write_review(tmp_path, {}, [dict(start=0, text="<script>")])
    page = (tmp_path / "report.html").read_text()
    assert "width=device-width" in page and "overflow-wrap:anywhere" in page
    assert page.count("review_required") == 1 and "NOT TESTED" in page
    assert "<script>" not in page and "&lt;em&gt;listen" in page
    assert path.read_bytes() == before
    path.write_text(json.dumps(data | {"thumbnail": "../other.jpg"}))
    with pytest.raises(ValueError, match="cover filename"):
        write_review(tmp_path)
