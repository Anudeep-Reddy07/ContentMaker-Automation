"""Restore/save compact state from a dedicated branch without touching the worktree."""

import argparse
import subprocess
import tempfile
from pathlib import Path

from core.config import load_config
from database.connection import Database
from topics.state import export_state, restore_state

BRANCH = "phase2-state"


def git(*args, cwd=None, check=True):
    return subprocess.run(["git", *args], cwd=cwd, check=check, capture_output=True, text=True)


def sync(mode, db, remote="origin"):
    root = Path(git("rev-parse", "--show-toplevel").stdout.strip())
    lookup = git("ls-remote", "--exit-code", "--heads", remote, BRANCH, check=False)
    if lookup.returncode not in {0, 2}:
        raise RuntimeError("cannot inspect state branch; refusing an empty-state fallback")
    exists = lookup.returncode == 0
    if exists:
        git("fetch", remote, f"refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}")
    if mode == "restore":
        if not exists:
            print("No state branch yet: first run")
            return
        blob = git("show", f"refs/remotes/origin/{BRANCH}:state.json").stdout
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text(blob)
            restore_state(db, path)
        print("Persistent state restored")
        return
    with tempfile.TemporaryDirectory() as directory:
        worktree = Path(directory) / "state"
        if exists:
            git("worktree", "add", "--detach", str(worktree), f"refs/remotes/origin/{BRANCH}")
        else:
            git("worktree", "add", "--detach", str(worktree), "HEAD")
            git("checkout", "--orphan", BRANCH, cwd=worktree)
            git("rm", "-rf", ".", cwd=worktree)
        try:
            export_state(db, worktree / "state.json")
            # Round-trip on a new instance before writing remote durable state.
            with Database(None) as check_db:
                restore_state(check_db, worktree / "state.json")
                assert len(check_db.query("SELECT * FROM topics")) == len(
                    db.query("SELECT * FROM topics")
                )
            git("add", "state.json", cwd=worktree)
            if git("diff", "--cached", "--quiet", cwd=worktree, check=False).returncode == 0:
                print("Persistent state unchanged; restore/save verified")
                return
            git(
                "-c",
                "user.name=github-actions[bot]",
                "-c",
                "user.email=41898282+github-actions[bot]@users.noreply.github.com",
                "commit",
                "-m",
                "Update compact Phase 2 history",
                cwd=worktree,
            )
            # Fast-forward only: concurrent/stale writes fail rather than lose history.
            git("push", remote, f"HEAD:refs/heads/{BRANCH}", cwd=worktree)
            print("Persistent state saved; round-trip verified")
        finally:
            git("worktree", "remove", "--force", str(worktree), cwd=root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["restore", "save"])
    args = parser.parse_args()
    with Database(load_config().database_path) as db:
        sync(args.mode, db)


if __name__ == "__main__":
    main()
