"""Sequential, isolated CPU stages sharing the same restored SQLite database."""

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from core.config import load_config
from database.connection import Database
from scripts.run_phase3 import priority
from scripts.run_phase6 import rights, validate
from storytelling.content import bibliography_only, scope_problem
from storytelling.models import Draft
from storytelling.pipeline import split_opening
from topics.evidence import missing_evidence
from topics.package import validate_package


def inventory(db, research):
    directory = research / "topic_packages"
    directory.mkdir(parents=True, exist_ok=True)
    for row in db.query("""SELECT p.payload FROM production_status p JOIN topics t ON t.topic_id=p.topic_id
          WHERE p.status='pending' AND t.state='selected' AND json_extract(p.payload,'$.inventory') IS NOT NULL
          ORDER BY json_extract(p.payload,'$.inventory.verified_at') DESC LIMIT 10"""):
        item = json.loads(row["payload"])["inventory"]
        if datetime.fromisoformat(item["verified_at"]) < datetime.now(UTC) - timedelta(days=3):
            continue
        package = item["package"]
        try:
            validate_package(package)
            for asset in package["accepted_media"]:
                rights(asset)
        except ValueError:
            continue
        path = directory / (package["topic"]["topic_id"] + ".json")
        if not path.exists():
            path.write_text(json.dumps(package))


def story_spend(story):
    """Each package reports cumulative client counters for its invocation."""
    ledger = story / "usage_history.json"
    history = json.loads(ledger.read_text()) if ledger.exists() else {}
    for path in story.glob("*/performance.json"):
        data = json.loads(path.read_text())
        key = data.get("billing_run") or "legacy"
        usage = data["groq"]
        if usage["requests"] >= history.get(key, {}).get("requests", 0):
            history[key] = {
                field: usage[field]
                for field in ("requests", "tokens", "charged_or_reserved_tokens")
            }
    if history:
        ledger.write_text(json.dumps(history, indent=2))
    return sum(m["requests"] for m in history.values()), sum(
        m["charged_or_reserved_tokens"] for m in history.values()
    )


def reopen_defective_draft(root, db, interrupted=None):
    """Reopen only a matching, unpublished review draft with a proven missing sentence."""
    chosen = root / "chosen.txt"
    if not interrupted and not chosen.exists():
        return
    ident = interrupted or chosen.read_text().strip()
    if not ident.isalnum():
        return
    rows = db.query(
        "SELECT payload FROM production_status WHERE status='script_ready' AND topic_id=?", (ident,)
    )
    if not rows:
        return
    old = json.loads(rows[0]["payload"])
    previous = old.get("production_package")
    story = root / "phase3" / "story" / ident
    source = story / "production_package.json"
    if (
        not previous
        or not source.exists()
        or json.loads(source.read_text()) != previous
        or old.get("publications")
        or (not interrupted and old.get("release", {}).get("status") != "review_required")
        or not old.get("draft")
    ):
        return
    draft = Draft.model_validate(old["draft"])
    if interrupted:
        if (
            old.get("release")
            or old.get("video")
            or old.get("audio", {}).get("status") != "audio_deferred"
        ):
            return
        lines = previous["script"]["segments"]
        if (
            old.get("prior_scripts")
            or not old.get("phrasing")
            or not any(s["text"].endswith("?") for s in lines[1:])
        ):
            return
        old.setdefault("prior_scripts", []).append(dict(script=previous, audio=old["audio"]))
        old.pop("production_package")
        old.pop("audio")
        old["status"] = "script_deferred"
        story_spend(story.parent)
        archive = root / "before_answer_repair" / ident
        archive.mkdir(parents=True)
        source.rename(archive / source.name)
        audio = root / "phase4" / ident
        if audio.exists():
            audio.rename(archive / "audio")
        with db.cursor() as cur:
            cur.execute(
                "UPDATE production_status SET status='script_deferred',payload=? WHERE topic_id=?",
                (json.dumps(old), ident),
            )
        return
    references = bibliography_only(
        previous["input_package"], root / "research" / "research_results.json"
    )
    if scope_problem(
        previous["brief"]["topic"]["primary_subject"],
        previous["narration"],
        previous["brief"]["claims"].values(),
    ):
        old["scope_revision"] = True
        references = True
    if references:
        old["replace_references"] = True
        old.pop("enriched", None)
        old.pop("draft", None)
        old.pop("bindings", None)
    else:
        if not split_opening(draft) or draft.segments[1].text in previous["narration"]:
            return
        # Keep the independently selected hook; audit the reconstructed story afresh.
        draft.selected_hook_id = previous["script"]["selected_hook_id"]
        draft.angle = next(h.text for h in draft.hooks if h.hook_id == draft.selected_hook_id)
        old["draft"] = draft.model_dump()
    old["prior_reviews"] = {
        key: old.pop(key) for key in list(old) if key.startswith(("review_", "hook_review_"))
    }
    old.setdefault("prior_releases", []).append(old.pop("release"))
    for k in ("production_package", "video", "audio"):
        old.pop(k, None)
    old["status"] = "script_deferred"
    story_spend(story.parent)
    archive = root / "before_opening_repair"
    archive.mkdir()
    for f in [source, chosen, root / "release", root / "phase4" / ident, root / "video" / ident]:
        if f.exists():
            f.rename(archive / (f.parent.name + "-" + f.name))
    with db.cursor() as cur:
        cur.execute(
            "UPDATE production_status SET status='script_deferred',payload=? WHERE topic_id=?",
            (json.dumps(old), ident),
        )


def main():
    os.environ["CONTENTMAKER_REVIEW_DRAFT"] = "1"
    root = Path("outputs")
    research = root / "research"
    release = root / "release"
    summary = {}

    def stage(name, *args):
        start = time.monotonic()
        try:
            subprocess.run(
                [sys.executable, "-m", "scripts.run_" + name, *map(str, args)], check=True
            )
        finally:
            if name == "phase3":
                story_spend(root / "phase3" / "story")
            summary[name] = summary.get(name, 0) + time.monotonic() - start
            (root / "pipeline_summary.json").write_text(json.dumps(summary, indent=2))

    root.mkdir(exist_ok=True)
    story = root / "phase3" / "story"
    if os.getenv("HYBRID_RECOVERY") == "1" and (root / "chosen.txt").exists():
        with Database(load_config().database_path) as db:
            reopen_defective_draft(root, db)
    archive = root / "prior_research"
    # Separate one explicitly requested legacy-to-hybrid recovery experiment.
    # Preserve original usage, then charge all later retries to this same allowance.
    experiment = root / "hybrid_baseline.json"
    if (
        os.getenv("HYBRID_RECOVERY") == "1"
        and not experiment.exists()
        and (story / "usage_history.json").exists()
        and (research / "performance.json").exists()
        and not list(story.glob("*/production_package.json"))
    ):
        previous = list(story.glob("*/performance.json"))
        if previous and all(
            "provider" not in event
            for file in previous
            for event in json.loads(file.read_text())["groq"]["attempts"]
        ):
            baseline = dict(
                story=json.loads((story / "usage_history.json").read_text()),
                research=[
                    json.loads(f.read_text())["groq"]
                    for f in (research / "performance.json", archive / "performance.json")
                    if f.exists()
                ],
            )
            experiment.write_text(json.dumps(baseline, indent=2))
            story.rename(root / "legacy_story")
    paths = list(research.glob("topic_packages/*.json"))
    if (
        paths
        and not archive.exists()
        and not list(story.glob("*/production_package.json"))
        and all(
            all(
                missing_evidence(c["text"]) for c in json.loads(path.read_text())["verified_claims"]
            )
            for path in paths
        )
    ):
        research.rename(archive)
    prior = json.loads((archive / "performance.json").read_text()) if archive.exists() else {}
    prior_groq = prior.get("groq", {})
    spent = prior_groq.get("charged_or_reserved_tokens", 0)
    attempts = prior_groq.get("requests", 0)
    # Preserve completed NO_SELECTION ledgers. Resume can still use fresh inventory.
    if (
        not list(research.glob("topic_packages/*.json"))
        and not (research / "performance.json").exists()
    ):
        previous_calls, cost = story_spend(story)
        request_limit = min(25 - attempts, 37 - attempts - previous_calls)
        token_limit = min(50000 - spent, 75000 - spent - cost)
        if (
            request_limit < 1
            or token_limit < 1000
            or prior.get("full_media_runs", 0) >= 3
            or prior.get("research_attempted", 0) >= 6
        ):
            raise SystemExit("shared recovery budget exhausted")
        stage(
            "phase2",
            "--category",
            os.getenv("CATEGORY") or "all",
            "--candidates",
            16,
            "--selected",
            2,
            "--research-budget",
            6 - prior.get("research_attempted", 0),
            "--media-budget",
            3 - prior.get("full_media_runs", 0),
            "--request-budget",
            request_limit,
            "--token-budget",
            token_limit,
            "--run-id",
            "research",
        )
    if os.getenv("CATEGORY", "all") == "all":
        with Database(load_config().database_path) as db:
            inventory(db, research)
    if not list(research.glob("topic_packages/*.json")):
        summary["status"] = "NO_SELECTION"
        (root / "pipeline_summary.json").write_text(json.dumps(summary, indent=2))
        raise SystemExit("NO_SELECTION: see research/rejected_topics.json")
    story = root / "phase3" / "story"
    candidates = sorted(research.glob("topic_packages/*.json"), key=priority, reverse=True)
    candidates.sort(key=lambda p: not (story / p.stem / "production_package.json").exists())
    for candidate in candidates[:3]:
        script = story / candidate.stem / "production_package.json"
        ident = script.parent.name
        audio = root / "phase4" / ident
        video = root / "video" / ident
        try:
            if script.exists() and os.getenv("HYBRID_RECOVERY") == "1":
                with Database(load_config().database_path) as db:
                    reopen_defective_draft(root, db, ident)
            if not script.exists():
                os.environ["STORY_BILLING_SUFFIX"] = ident
                metrics = json.loads((research / "performance.json").read_text())["groq"]
                previous_calls, previous_cost = story_spend(story)
                remaining = 75000 - spent - metrics["charged_or_reserved_tokens"] - previous_cost
                calls = 37 - attempts - metrics["requests"] - previous_calls
                if experiment.exists():
                    remaining = 35000 - previous_cost
                    calls = 12 - previous_calls
                if remaining < 1000 or calls < 1:
                    summary[ident] = "Shared research and story budget exhausted"
                    continue
                stage(
                    "phase3",
                    "--input",
                    research,
                    "--run-id",
                    "story",
                    "--topic-id",
                    ident,
                    "--token-budget",
                    min(remaining, 35000),
                    "--request-budget",
                    min(calls, 15),
                )
            if not (audio / "audio_production_package.json").exists():
                stage("phase4", "--input", script, "--run-id", ident)
            if not (video / "video_package.json").exists():
                stage("phase5", audio, script.parent, video)
            if not (release / "publishing_package.json").exists():
                stage(
                    "phase6",
                    video,
                    audio,
                    script.parent,
                    release,
                    "--source-run",
                    os.environ["GITHUB_RUN_ID"],
                )
            with Database(load_config().database_path) as db:
                validate(release, video, audio, db)
            shutil.copyfile(video / "frames.jpg", release / "contact_sheet.jpg")
            shutil.copyfile(script.parent / "narration.txt", release / "narration.txt")
            (root / "chosen.txt").write_text(ident)
            return
        except (subprocess.CalledProcessError, ValueError) as exc:
            summary[ident] = str(exc)
    (root / "pipeline_summary.json").write_text(json.dumps(summary, indent=2))
    raise SystemExit("NO_PRODUCTION_PACKAGE")


if __name__ == "__main__":
    main()
