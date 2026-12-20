"""Read-only OAuth check independent of all production assets."""

import json
import os
import time
from pathlib import Path

import httpx

from scripts.youtube_api import PublicationError, YouTube


def main():
    start = time.monotonic()
    creds = {
        k: os.getenv("YT_" + k.upper()) for k in ("client_id", "client_secret", "refresh_token")
    }
    report = dict(
        run=os.getenv("GITHUB_RUN_ID"),
        available={k: bool(v) for k, v in creds.items()},
        match=False,
    )
    with httpx.Client(timeout=25) as client:
        api = YouTube(client)
        try:
            if not all(creds.values()):
                raise PublicationError("missing_credentials")
            channel = api.authenticate(creds, os.getenv("YT_CHANNEL_ID"))
            report.update(channel=channel, match=True)
        except Exception as exc:
            report["failure"] = (
                str(exc) if isinstance(exc, PublicationError) else type(exc).__name__
            )
        report.update(
            refresh=bool(api.token),
            requests=api.calls,
            scopes=getattr(api, "scopes", None),
            seconds=time.monotonic() - start,
        )
    Path("authentication_report.json").write_text(json.dumps(report, indent=2))
    if not report["match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
