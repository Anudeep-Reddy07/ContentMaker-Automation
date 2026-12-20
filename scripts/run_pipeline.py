"""Sequential, isolated CPU stages sharing the same restored SQLite database."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from core.config import load_config
from database.connection import Database
from scripts.run_phase6 import validate


def main():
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
            summary[name] = time.monotonic() - start
            (root / "pipeline_summary.json").write_text(json.dumps(summary, indent=2))

    root.mkdir(exist_ok=True)
    if not list(research.glob("topic_packages/*.json")):
        stage(
            "phase2",
            "--category",
            os.getenv("CATEGORY") or "all",
            "--candidates",
            16,
            "--selected",
            2,
            "--research-budget",
            6,
            "--media-budget",
            3,
            "--request-budget",
            25,
            "--token-budget",
            50000,
            "--run-id",
            "research",
        )
    if not list(research.glob("topic_packages/*.json")):
        summary["status"] = "NO_SELECTION"
        (root / "pipeline_summary.json").write_text(json.dumps(summary, indent=2))
        raise SystemExit("NO_SELECTION: see research/rejected_topics.json")
    story = root / "phase3" / "story"
    if not list(story.glob("*/production_package.json")):
        stage("phase3", "--input", research, "--run-id", "story", "--max-packages", 2)
    for script in sorted(story.glob("*/production_package.json")):
        ident = script.parent.name
        audio = root / "phase4" / ident
        video = root / "video" / ident
        try:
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
        except subprocess.CalledProcessError as exc:
            summary[ident] = str(exc)
    raise SystemExit("NO_PRODUCTION_PACKAGE")


if __name__ == "__main__":
    main()
