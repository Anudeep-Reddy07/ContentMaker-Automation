"""Mocked end-to-end topic selection and real local Git persistence."""

import json
import subprocess
from unittest.mock import AsyncMock

import pytest

from database.connection import Database
from scripts.phase2_state import sync
from tests.unit.test_topics import assessment, draft, evidence, topic
from topics.config import load
from topics.llm import Deferred
from topics.models import Assessments, EvidenceReview, Research
from topics.pipeline import Pipeline
from topics.research import verify
from topics.store import Store


class LLM:
    async def ask(self, *args):
        return Assessments(items=[assessment()])

    def metrics(self):
        return dict(requests=0, tokens=0)


@pytest.mark.parametrize("assets,selected", [(3, 1), (2, 0)])
async def test_end_to_end_and_media_gate(tmp_path, assets, selected):
    settings = load()
    with Database(None) as db:
        store = Store(db)
        discovery = AsyncMock()
        discovery.errors = []
        discovery.run.return_value = [topic()]
        claims = verify(
            draft(),
            evidence(),
            EvidenceReview(supported_pairs=["0:s:0", "0:s:1"], contradicted_pairs=[]),
        )
        researcher = AsyncMock()
        researcher.run.return_value = Research(
            topic_id=topic().topic_id, sources=evidence(), claims=claims, accepted=True
        )
        media = AsyncMock()
        media.preflight.return_value = dict(eligible_estimate=5, errors=[])
        media.retrieve.return_value = [
            dict(candidate_id=str(i), license_name="CC0", claim_mapping=[]) for i in range(assets)
        ]
        pipeline = Pipeline(settings, store, discovery, LLM(), researcher, media, output=tmp_path)
        path = await pipeline.run(["Animals"])
        assert len(pipeline.selected) == selected
        assert media.retrieve.call_count == 1
        assert len(list((path / "topic_packages").glob("*.json"))) == selected
        performance = json.loads((path / "performance.json").read_text())
        assert performance["full_media_runs"] == 1
        assert performance["claims_verified"] == 1
        assert performance["multiple_source_topics"] == 1
        assert performance["single_source_topics"] == 0
        assert performance["accepted_media_assets"] == assets
        assert performance["pipeline_status"] == ("SELECTED" if selected else "NO_SELECTION")
        for filename in [
            "discovered_topics.json",
            "shortlisted_topics.json",
            "research_results.json",
            "selected_topics.json",
            "rejected_topics.json",
            "execution.log",
            "report.html",
        ]:
            assert (path / filename).exists()
        again = Pipeline(settings, store, discovery, LLM(), researcher, media, output=tmp_path)
        await again.run(["Animals"])
        assert not again.selected
        assert media.retrieve.call_count == 1


async def test_quota_defers_without_fabricated_research(tmp_path):
    with Database(None) as db:
        discovery = AsyncMock()
        discovery.errors = []
        discovery.run.return_value = [topic()]
        llm = LLM()
        llm.ask = AsyncMock(side_effect=Deferred("quota exhausted"))
        researcher, media = AsyncMock(), AsyncMock()
        pipeline = Pipeline(load(), Store(db), discovery, llm, researcher, media, output=tmp_path)
        await pipeline.run(["Animals"])
        assert pipeline.rejected[0]["state"] == "deferred"
        assert pipeline.rejected[0]["retry_at"]
        researcher.run.assert_not_called()
        media.retrieve.assert_not_called()


def test_state_survives_separate_git_checkouts(tmp_path, monkeypatch):
    def git(*args, cwd):
        subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)

    remote, first, second = (tmp_path / name for name in ["remote.git", "first", "second"])
    remote.mkdir()
    git("init", "--bare", cwd=remote)
    first.mkdir()
    git("init", cwd=first)
    git("config", "user.email", "test@example.org", cwd=first)
    git("config", "user.name", "Test", cwd=first)
    (first / "README").write_text("test")
    git("add", ".", cwd=first)
    git("commit", "-m", "initial", cwd=first)
    git("remote", "add", "origin", str(remote), cwd=first)
    git("push", "origin", "HEAD", cwd=first)
    monkeypatch.chdir(first)
    with Database(None) as db:
        sync("restore", db)
        Store(db).discover(topic(), "one")
        sync("save", db)
    git("clone", str(remote), str(second), cwd=tmp_path)
    monkeypatch.chdir(second)
    with Database(None) as db:
        sync("restore", db)
        assert Store(db).duplicate(topic())
        sync("save", db)
    files = subprocess.check_output(
        ["git", "ls-tree", "--name-only", "origin/phase2-state"], cwd=second, text=True
    )
    assert files.strip() == "state.json"


async def test_media_adapter_calls_existing_phase1(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from core.config import load_config
    from core.schemas import MediaCandidate
    from database.repository import Repository
    from topics.media import Media

    config = load_config()
    config.settings.app.output_dir = str(tmp_path)
    asset = MediaCandidate(
        candidate_id="a",
        provider="wikimedia",
        media_type="image",
        media_url="https://example.org/a.jpg",
        license_status="verified",
        decision="accepted",
        local_path=str(tmp_path / "run" / "media" / "a.jpg"),
        content_sha256="digest",
        phash="0000000000000000",
    )
    calls = []

    class ExistingPipeline:
        def __init__(self, cfg, options, repository):
            calls.append(options)

        async def run(self):
            return SimpleNamespace(accepted=[asset]), tmp_path

    monkeypatch.setattr("topics.media.Phase1Pipeline", ExistingPipeline)
    monkeypatch.setattr("topics.media.build_providers", lambda *args: {})
    with Database(None) as db:
        adapter = Media(config, Repository(db), None, "run")
        claims = verify(
            draft(),
            evidence(),
            EvidenceReview(supported_pairs=["0:s:0", "0:s:1"], contradicted_pairs=[]),
        )
        assets = await adapter.retrieve(topic(), claims)
    assert calls[0].subject == "Axolotl"
    assert "regenerate" in calls[0].context
    assert assets[0]["claim_mapping"][0]["verified_fact_depiction"] is False
    assert assets[0]["artifact_path"] == "media/a.jpg"
