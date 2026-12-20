"""Bounded YouTube Data API client. Errors never carry request URLs or bodies."""

import random
import re
import time
from urllib.parse import urlsplit

import httpx

API = "https://www.googleapis.com/youtube/v3/"
UPLOAD = "https://www.googleapis.com/upload/youtube/v3/"
CHUNK = 4 * 1024 * 1024


class PublicationError(Exception):
    pass


def data(response):
    try:
        obj = response.json()
        if not isinstance(obj, dict):
            raise ValueError
        return obj
    except ValueError:
        raise PublicationError("invalid_api_response") from None


class YouTube:
    def __init__(self, client, wait=time.sleep):
        self.client = client
        self.wait = wait
        self.token = None
        self.calls = 0
        self.retries = 0
        self.inserts = 0

    def pause(self, i):
        self.retries += 1
        self.wait(2**i + random.random())

    def send(self, method, url, *, read=False, **kwargs):
        headers = {
            **({"Authorization": "Bearer " + self.token} if self.token else {}),
            **kwargs.pop("headers", {}),
        }
        for i in range(3 if read else 1):
            self.calls += 1
            try:
                r = self.client.request(method, url, headers=headers, **kwargs)
            except httpx.HTTPError:
                if read and i < 2:
                    self.pause(i)
                    continue
                raise PublicationError("transport_failure") from None
            if read and (r.status_code == 429 or r.status_code >= 500) and i < 2:
                self.pause(i)
                continue
            return r

    @staticmethod
    def check(r):
        if not 200 <= r.status_code < 300:
            reason = ""
            try:
                value = r.json()["error"]["errors"][0]["reason"]
                if value in {
                    "quotaExceeded",
                    "dailyLimitExceeded",
                    "uploadLimitExceeded",
                    "forbidden",
                    "insufficientPermissions",
                    "rateLimitExceeded",
                    "invalidPublishAt",
                }:
                    reason = "_" + value
            except (KeyError, IndexError, TypeError, ValueError):
                pass
            raise PublicationError(f"http_{r.status_code}{reason}")
        return data(r)

    def authenticate(self, credentials, expected):
        if not expected:
            raise PublicationError("expected_channel_missing")
        r = self.send(
            "POST",
            "https://oauth2.googleapis.com/token",
            data={**credentials, "grant_type": "refresh_token"},
        )
        if r.status_code in (400, 401):
            code = data(r).get("error")
            raise PublicationError(
                code if code in ("invalid_client", "invalid_grant") else "oauth_denied"
            )
        response = self.check(r)
        self.scopes = [
            s
            for s in response.get("scope", "").split()
            if s.startswith("https://www.googleapis.com/auth/")
        ]
        token = response.get("access_token")
        if not isinstance(token, str) or not token:
            raise PublicationError("oauth_refresh_failed")
        self.token = token
        items = self.check(
            self.send(
                "GET", API + "channels", read=True, params={"mine": "true", "part": "snippet"}
            )
        ).get("items", [])
        if len(items) != 1 or items[0].get("id") != expected:
            raise PublicationError("channel_identity_mismatch")
        return {"id": expected, "name": items[0]["snippet"]["title"], "status": "confirmed"}

    def upload(self, path, body):
        size = path.stat().st_size
        self.inserts += 1
        r = self.send(
            "POST",
            UPLOAD + "videos",
            params={
                "uploadType": "resumable",
                "part": "snippet,status",
                "notifySubscribers": "false",
            },
            json=body,
            headers={"X-Upload-Content-Type": "video/mp4", "X-Upload-Content-Length": str(size)},
        )
        if r.status_code not in (200, 201):
            self.check(r)
        session = r.headers.get("location", "")
        u = urlsplit(session)
        if u.scheme != "https" or u.netloc not in {"www.googleapis.com", "youtube.googleapis.com"}:
            raise PublicationError("invalid_session_origin")
        offset = 0
        attempts = 0
        probe = False
        with path.open("rb") as f:
            while offset < size or probe:
                f.seek(offset)
                chunk = b"" if probe else f.read(CHUNK)
                boundary = (
                    f"bytes */{size}"
                    if probe
                    else f"bytes {offset}-{offset + len(chunk) - 1}/{size}"
                )
                try:
                    r = self.send(
                        "PUT",
                        session,
                        content=chunk,
                        headers={"Content-Range": boundary, "Content-Type": "video/mp4"},
                    )
                    if r.status_code in (200, 201):
                        video_id = self.check(r).get("id", "")
                        if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
                            raise PublicationError("invalid_video_id")
                        return video_id
                    if r.status_code == 308:
                        value = r.headers.get("range", "")
                        match = re.fullmatch(r"bytes=0-(\d+)", value)
                        new = int(match[1]) + 1 if match else 0
                        if (
                            (value and not match)
                            or new < offset
                            or new > size
                            or (not probe and new > offset + len(chunk))
                        ):
                            raise PublicationError("invalid_acknowledgement")
                        if new > offset:
                            offset = new
                            probe = offset == size
                            attempts = 0
                            continue
                        if probe and new < size:
                            probe = False
                            continue
                    elif r.status_code != 429 and r.status_code < 500:
                        self.check(r)
                except PublicationError as exc:
                    if str(exc) != "transport_failure":
                        raise
                attempts += 1
                if attempts > 3:
                    break
                self.pause(attempts - 1)
                probe = True
        raise PublicationError("upload_uncertain")

    def inspect(self, video_id, channel):
        items = self.check(
            self.send(
                "GET",
                API + "videos",
                read=True,
                params={"id": video_id, "part": "snippet,status,processingDetails"},
            )
        ).get("items", [])
        if (
            len(items) != 1
            or items[0].get("id") != video_id
            or items[0]["snippet"]["channelId"] != channel
        ):
            raise PublicationError("video_confirmation_unavailable")
        return items[0]

    def promote(self, item, body):
        current = item["status"]
        if (
            current.get("privacyStatus") != "private"
            or current.get("publishAt")
            or item["processingDetails"]["processingStatus"] != "succeeded"
        ):
            raise PublicationError("promotion_requires_processed_private_video")
        keep = (
            "license",
            "embeddable",
            "publicStatsViewable",
            "selfDeclaredMadeForKids",
            "containsSyntheticMedia",
        )
        status = {k: current[k] for k in keep if k in current}
        status.update(body["status"])
        # Limit the update to status so localizations and snippet fields survive.
        response = self.check(
            self.send(
                "PUT",
                API + "videos",
                params={"part": "status"},
                json={"id": item["id"], "status": status},
            )
        )
        if response.get("id") != item["id"]:
            raise PublicationError("promotion_uncertain")

    def thumbnail(self, path, video_id):
        if path.stat().st_size > 2 * 1024 * 1024:
            return "thumbnail_manual_required"
        try:
            result = self.check(
                self.send(
                    "POST",
                    UPLOAD + "thumbnails/set",
                    params={"videoId": video_id, "uploadType": "media"},
                    content=path.read_bytes(),
                    headers={"Content-Type": "image/jpeg"},
                )
            )
            if any(x.get("default", {}).get("url") for x in result.get("items", [])):
                return "confirmed"
        except PublicationError:
            pass
        return "thumbnail_manual_required"
