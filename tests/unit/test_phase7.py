import httpx
import pytest

from scripts.run_phase7 import authorize, decision, execute, request, schedule
from scripts.youtube_api import PublicationError, YouTube
from storytelling.integrity import digest

PKG = dict(
    topic_id="T",
    duplicate_key="abc",
    status="review_required",
    rights_status="passed",
    factual_audit={"status": "passed"},
    metadata=dict(title="T", description="D", categoryId="27", language="en", tags=[]),
)
ENV = dict(
    GITHUB_ACTOR="owner",
    YT_APPROVERS="owner",
    GITHUB_REF="refs/heads/main",
    GITHUB_EVENT_NAME="workflow_dispatch",
)
CHOICES = dict(kids=False, synthetic=True, age_restriction=False)


def client(handler):
    return YouTube(httpx.Client(transport=httpx.MockTransport(handler)), wait=lambda _: None)


def test_decision_and_approval():
    d = decision(PKG, "private_stage", "UC", CHOICES)
    assert authorize(PKG, d, "owner", digest(d), ENV) == "explicit_dispatch"
    assert request(PKG, d)["status"] == {
        "privacyStatus": "private",
        "selfDeclaredMadeForKids": False,
        "containsSyntheticMedia": True,
    }
    public = decision(PKG, "publish", "UC", CHOICES)
    with pytest.raises(PublicationError, match="human_review"):
        authorize(PKG, public, "owner", digest(public), ENV)
    with pytest.raises(PublicationError, match="approval"):
        authorize(PKG, {**d, "synthetic": False}, "owner", digest(d), ENV)


def test_time():
    assert schedule("2090-08-10T18:00:00+05:30") == "2090-08-10T12:30:00Z"
    for stamp in ["2090-01-01T12:00", "2000-01-01T00:00:00Z", "invalid"]:
        with pytest.raises(PublicationError):
            schedule(stamp)


def test_dry_without_credentials(tmp_path):
    api = client(lambda _: pytest.fail("network write"))
    report = {}
    execute(
        PKG,
        tmp_path,
        None,
        api,
        "dry_run",
        decision(PKG, "private_stage", "", {}),
        "",
        {},
        report,
        lambda _: pytest.fail("state write"),
    )
    assert report["status"] == "simulated"
    assert not api.calls


def test_auth_mismatch_and_redaction():
    def server(r):
        if r.url.path.endswith("token"):
            return httpx.Response(200, json={"access_token": "secret"})
        assert r.headers["Authorization"] == "Bearer secret"
        return httpx.Response(200, json={"items": [{"id": "wrong"}]})

    with pytest.raises(PublicationError, match="channel_identity_mismatch"):
        client(server).authenticate({}, "UC")
    with pytest.raises(PublicationError, match=r"^http_403_quotaExceeded$"):
        YouTube.check(
            httpx.Response(
                403, json={"error": {"errors": [{"message": "private", "reason": "quotaExceeded"}]}}
            )
        )


def test_chunk_reconciles_without_duplicate(tmp_path):
    path = tmp_path / "clip"
    path.write_bytes(b"123456")
    calls = []

    def server(r):
        calls.append(r.method)
        if r.method == "POST":
            return httpx.Response(
                200, headers={"Location": "https://www.googleapis.com/upload/session"}
            )
        if len(calls) == 2:
            raise httpx.ReadTimeout("sensitive url")
        if len(calls) == 3:
            assert r.headers["content-range"] == "bytes */6"
            return httpx.Response(308, headers={"Range": "bytes=0-2"})
        assert r.content == b"456"
        return httpx.Response(201, json={"id": "abcdefghijk"})

    assert client(server).upload(path, {}) == "abcdefghijk"
    assert calls == ["POST", "PUT", "PUT", "PUT"]


def test_thumbnail_refusal_keeps_manual_fallback(tmp_path):
    path = tmp_path / "thumb"
    path.write_bytes(b"jpeg")
    assert (
        client(lambda _: httpx.Response(403)).thumbnail(path, "abcdefghijk")
        == "thumbnail_manual_required"
    )


def test_durable_reservation_and_reconciliation(tmp_path):
    import json

    from database.connection import Database
    from topics.state import export_state, restore_state

    db = Database(None)
    with db.cursor() as c:
        c.execute("INSERT INTO topics VALUES ('T','t','t','selected',NULL,'{}')")
        c.execute("INSERT INTO production_status VALUES ('T','script_ready','{}')")
    d = decision(PKG, "private_stage", "UC", CHOICES)
    env = {**ENV, "YT_CLIENT_ID": "test", "YT_CLIENT_SECRET": "test", "YT_REFRESH_TOKEN": "test"}

    class Remote:
        def authenticate(self, *_):
            return {"id": "UC"}

        def upload(self, *_):
            restored = Database(None)
            restore_state(restored, tmp_path / "state.json")
            saved = json.loads(
                restored.query("SELECT payload FROM production_status")[0]["payload"]
            )
            assert next(iter(saved["publications"].values()))["status"] == "uploading"
            raise PublicationError("upload_uncertain")

    def save(db):
        export_state(db, tmp_path / "state.json")

    with pytest.raises(PublicationError, match="uncertain"):
        execute(PKG, tmp_path, db, Remote(), "private_stage", d, digest(d), env, {}, save)
    fresh = Database(None)
    restore_state(fresh, tmp_path / "state.json")
    with pytest.raises(PublicationError, match="requires_reconciliation"):
        execute(PKG, tmp_path, fresh, Remote(), "private_stage", d, digest(d), env, {}, save)


def test_owner_is_bound_to_repository_and_public_disabled():
    env = {
        **ENV,
        "YT_APPROVERS": "",
        "GITHUB_REPOSITORY_OWNER": "owner",
        "GITHUB_REPOSITORY": "owner/ContentMaker-Automation",
    }
    d = decision(PKG, "private_stage", "UC", CHOICES)
    assert authorize(PKG, d, "owner", digest(d), env) == "explicit_dispatch"
    with pytest.raises(PublicationError):
        authorize(PKG, d, "collaborator", digest(d), env)
    d = decision(PKG, "publish", "UC", {**CHOICES, "human_review_complete": True})
    with pytest.raises(PublicationError, match="public_disabled"):
        authorize(PKG, d, "owner", digest(d), env)


def test_status_only_promotion():
    import json

    def server(r):
        assert r.method == "PUT" and r.url.params["part"] == "status"
        payload = json.loads(r.content)
        assert payload["status"]["embeddable"] is False
        assert payload["status"]["privacyStatus"] == "public"
        return httpx.Response(200, json={"id": "existing"})

    api = client(server)
    remote = dict(
        id="existing",
        status=dict(privacyStatus="private", embeddable=False),
        processingDetails=dict(processingStatus="succeeded"),
    )
    api.promote(remote, {"status": {"privacyStatus": "public"}})
    remote["status"]["privacyStatus"] = "public"
    with pytest.raises(PublicationError):
        api.promote(remote, {})
    assert api.inserts == 0


def test_clip_time_respects_analyzed_window():
    from scripts.run_phase5 import clip_start

    asset = dict(
        duration=30,
        analysis_window_seconds=10,
        frame_evidence=[dict(timestamp_s=8, subject_score=1, semantic_score=1, quality_score=1)],
    )
    assert clip_start(asset, 3) == 6.5
    assert clip_start(asset, 12) == 0


def test_auth_check_mapping_and_independence():
    from pathlib import Path

    import yaml

    jobs = yaml.safe_load(Path(".github/workflows/phase7-test.yml").read_text())["jobs"]
    auth = str(jobs["authentication"])
    assert "download" not in auth and "phase2_state" not in auth
    assert "vars.YOUTUBE_CHANNEL_ID" in auth
    for field in ("CLIENT_ID", "CLIENT_SECRET", "REFRESH_TOKEN"):
        assert "secrets.YOUTUBE_" + field in auth


def test_slot_rollover_and_daily_limit():
    from datetime import UTC, datetime

    from scripts.run_phase7 import next_slot

    now = datetime(2030, 1, 2, 12, tzinfo=UTC)
    assert next_slot({"slots": ["18:30", "20:00"]}, [now], now) == "2030-01-03T13:00:00+00:00"
