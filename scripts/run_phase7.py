"""Manual, content-bound publication with durable reservations before network writes."""

import argparse
import html
import json
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from core.config import load_config
from database.connection import Database
from scripts.phase2_state import sync
from scripts.run_phase4 import write
from scripts.run_phase6 import validate
from scripts.youtube_api import PublicationError, YouTube
from storytelling.integrity import digest


def schedule(value):
    if not value:
        raise PublicationError("schedule_missing")
    try:
        when = datetime.fromisoformat(value)
    except ValueError:
        raise PublicationError("invalid_schedule") from None
    if when.tzinfo is None or when <= datetime.now(UTC):
        raise PublicationError("schedule_requires_future_offset_time")
    return when.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def next_slot(settings, history, now):
    zone = ZoneInfo(settings.get("timezone", "Asia/Kolkata"))
    local = now.astimezone(zone)
    ready = now + timedelta(minutes=max(1, settings.get("lead_minutes", 30)))
    spacing = timedelta(minutes=max(0, settings.get("spacing_minutes", 120)))
    for offset in range(32):
        date = local.date() + timedelta(days=offset)
        if sum(t.astimezone(zone).date() == date for t in history) >= settings.get(
            "daily_limit", 1
        ):
            continue
        for slot in sorted(settings["slots"]):
            stamp = datetime.strptime(slot, "%H:%M").time()
            candidate = datetime.combine(date, stamp, zone).astimezone(UTC)
            if candidate >= ready and all(abs(candidate - t) >= spacing for t in history):
                return candidate.isoformat()
    raise PublicationError("no_available_slot")


def decision(pkg, mode, channel, choices):
    if mode not in {"private_stage", "publish", "schedule"}:
        raise PublicationError("invalid_intent")
    when = schedule(choices.get("publish_at")) if mode == "schedule" else None
    if mode != "schedule" and choices.get("publish_at"):
        raise PublicationError("unexpected_schedule")
    return dict(
        version=1,
        package=digest(pkg),
        topic=pkg["topic_id"],
        video=pkg["duplicate_key"],
        channel=channel,
        mode=mode,
        publish_at=when,
        kids=choices.get("kids"),
        synthetic=choices.get("synthetic"),
        age_restriction=choices.get("age_restriction"),
        human_review_complete=choices.get("human_review_complete", False),
        thumbnail=choices.get("thumbnail", False),
    )


def request(pkg, d):
    m = pkg["metadata"]
    status = {"privacyStatus": "public" if d["mode"] == "publish" else "private"}
    for key, field in [
        ("kids", "selfDeclaredMadeForKids"),
        ("synthetic", "containsSyntheticMedia"),
    ]:
        if type(d[key]) is bool:
            status[field] = d[key]
    if d["publish_at"]:
        status["publishAt"] = d["publish_at"]
    return {
        "snippet": {
            "title": m["title"],
            "description": m["description"],
            "categoryId": m["categoryId"],
            "defaultLanguage": m["language"],
            "tags": m["tags"],
        },
        "status": status,
    }


def authorize(pkg, d, actor, ref, env):
    if "technical" in pkg:
        from core.review import require_duration

        try:
            require_duration(pkg["technical"].get("duration", 0))
            require_duration(pkg["technical"].get("audio_duration", 0))
        except ValueError as exc:
            raise PublicationError("production_duration_required") from exc
    if (
        not d["channel"]
        or any(type(d[k]) is not bool for k in ("kids", "synthetic", "thumbnail"))
        or d["age_restriction"] is not False
    ):
        raise PublicationError("channel_audience_or_disclosure_unresolved")
    if (
        pkg["status"] not in {"release_ready", "review_required"}
        or pkg["rights_status"] != "passed"
        or pkg["factual_audit"]["status"] != "passed"
    ):
        raise PublicationError("release_gate_failed")
    if (
        env.get("GITHUB_REF") != "refs/heads/main"
        or env.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
    ):
        raise PublicationError("trusted_dispatch_required")
    if (
        d["mode"] != "private_stage"
        and pkg["status"] == "review_required"
        and d["human_review_complete"] is not True
    ):
        raise PublicationError("human_review_required")
    if d["mode"] != "private_stage" and env.get("YT_PUBLIC_ENABLED") != "true":
        raise PublicationError("public_disabled")
    listed = env.get("YT_APPROVERS", "")
    owner = bool(
        actor
        and actor == env.get("GITHUB_REPOSITORY_OWNER")
        and env.get("GITHUB_REPOSITORY") == actor + "/ContentMaker-Automation"
    )
    if (actor in listed.split(",") if listed else owner) and actor and ref == digest(d):
        return "explicit_dispatch"
    policy = json.loads(env.get("YT_POLICY") or "{}")
    if (
        policy.get("enabled") is True
        and d["mode"] != "private_stage"
        and pkg["status"] == "release_ready"
        and pkg["publication_eligible"] is True
        and policy.get("channel") == d["channel"]
        and pkg["metadata"]["categoryId"] in policy.get("categories", [])
        and d["mode"] in policy.get("modes", [])
        and pkg["editorial"]["score"] >= policy["minimum_score"]
        and policy.get("kids") is d["kids"]
        and policy.get("synthetic") is d["synthetic"]
        and all(
            c["risk"] in policy.get("allowed_risks", [])
            for c in pkg["factual_audit"]["claims"].values()
        )
    ):
        return "configured_policy_" + digest(policy)
    raise PublicationError("exact_release_approval_required")


def execute(pkg, root, db, api, mode, d, ref, env, report, save):
    report["publication_request"] = body = request(pkg, d)
    report["publication_policy_report"] = {
        "release_status": pkg["status"],
        "approval_digest": digest(d),
        "parameters": d,
        "publication_authorized": False,
    }
    creds = {k: env.get("YT_" + k.upper()) for k in ["client_id", "client_secret", "refresh_token"]}
    if any(creds.values()) or mode != "dry_run":
        if not all(creds.values()):
            raise PublicationError("oauth_credentials_missing")
        report["channel_verification"] = api.authenticate(creds, d["channel"])
    if mode == "dry_run":
        try:
            authorize(pkg, d, env.get("GITHUB_ACTOR", ""), ref, env)
        except PublicationError as exc:
            report["publication_policy_report"]["live_blocker"] = str(exc)
    if mode in {"dry_run", "auth_check"}:
        report["status"] = "simulated" if mode == "dry_run" else "confirmed"
        return
    actor = env.get("GITHUB_ACTOR", "")
    if env.get("GITHUB_TRIGGERING_ACTOR", actor) != actor:
        raise PublicationError("rerun_requires_original_approver")
    approval = authorize(pkg, d, actor, ref, env)
    report["publication_policy_report"]["publication_authorized"] = True
    key = digest([d["channel"], d["video"]])
    op_id = digest([d, approval])

    def persist():
        with db.cursor() as c:
            payload = json.loads(
                c.execute(
                    "SELECT payload FROM production_status WHERE topic_id=?", (pkg["topic_id"],)
                ).fetchone()["payload"]
            )
            payload.setdefault("publications", {})[key] = receipt
            c.execute(
                "UPDATE production_status SET payload=? WHERE topic_id=?",
                (json.dumps(payload), pkg["topic_id"]),
            )
        save(db)

    for row in db.query("SELECT payload FROM production_status"):
        prior = json.loads(row["payload"]).get("publications", {}).get(key)
        if prior:
            report["upload_receipt"] = prior
            if (
                prior["identity"] != op_id
                and prior.get("video_id")
                and prior["status"] == "uploaded_private"
                and mode in {"schedule", "publish"}
                and prior["parameters"]["package"] == d["package"]
            ):
                receipt = prior
                remote = api.inspect(prior["video_id"], d["channel"])
                if d["publish_at"]:
                    schedule(d["publish_at"])
                receipt["staging"] = dict(prior)
                receipt.update(
                    identity=op_id,
                    parameters=d,
                    status="promotion_pending",
                    actor=actor,
                    approval_digest=digest(d),
                    run=env.get("GITHUB_RUN_ID"),
                )
                persist()
                api.promote(remote, body)
            if prior["identity"] != op_id or not prior.get("video_id"):
                raise PublicationError("existing_upload_requires_reconciliation")
            receipt = prior
            break
    else:
        receipt = dict(
            identity=op_id,
            parameters=d,
            run=env.get("GITHUB_RUN_ID"),
            approval=approval,
            actor=actor,
            approval_digest=digest(d),
            status="upload_preparing",
            started=datetime.now(UTC).isoformat(),
        )
        report["upload_receipt"] = receipt
        persist()
        receipt["status"] = "uploading"
        persist()
        try:
            if d["publish_at"]:
                schedule(d["publish_at"])
            started = time.monotonic()
            receipt["video_id"] = api.upload(root / "short.mp4", body)
            receipt["upload_seconds"] = time.monotonic() - started
            receipt["confirmed_at"] = datetime.now(UTC).isoformat()
            receipt["url"] = "https://www.youtube.com/watch?v=" + receipt["video_id"]
            receipt["status"] = "processing"
        except PublicationError as e:
            receipt.update(status="upload_uncertain", error=str(e))
            persist()
            raise
        persist()
    report["upload_receipt"] = receipt
    for i in range(3):
        item = api.inspect(receipt["video_id"], d["channel"])
        status = item["status"]
        processing = item.get("processingDetails", {}).get("processingStatus", "unknown")
        report["processing_status"] = {"status": processing}
        receipt.update(
            privacy=status["privacyStatus"],
            processing=processing,
            publish_at=status.get("publishAt"),
        )
        if status.get("uploadStatus") in {"failed", "rejected", "deleted"} or processing in {
            "failed",
            "terminated",
        }:
            receipt["status"] = "upload_failed"
            persist()
            raise PublicationError("processing_failed")
        if processing == "succeeded":
            break
        if i < 2:
            api.wait(5 * (i + 1))
    if processing == "succeeded":
        if status["privacyStatus"] != body["status"]["privacyStatus"] or (
            d["publish_at"]
            and datetime.fromisoformat(status.get("publishAt") or "1970-01-01T00:00:00Z")
            != datetime.fromisoformat(d["publish_at"])
        ):
            receipt["status"] = "upload_deferred"
            persist()
            raise PublicationError("privacy_or_schedule_not_confirmed")
        receipt["status"] = {
            "private_stage": "uploaded_private",
            "schedule": "scheduled",
            "publish": "published",
        }[mode]
        if d["publish_at"]:
            report["scheduling_status"] = {
                "status": "confirmed",
                "publish_at": receipt["publish_at"],
            }
        if d["thumbnail"] and not receipt.get("thumbnail"):
            receipt["thumbnail"] = api.thumbnail(root / pkg["thumbnail"], receipt["video_id"])
        report["thumbnail_status"] = {"status": receipt.get("thumbnail", "not_requested")}
    persist()
    report["status"] = receipt["status"]


def main():
    parser = argparse.ArgumentParser()
    for k in ["root", "video", "audio", "out"]:
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = os.environ
    started = time.monotonic()
    names = [
        "publication_request",
        "publication_policy_report",
        "channel_verification",
        "upload_receipt",
        "processing_status",
        "thumbnail_status",
        "scheduling_status",
    ]
    report = {k: {"status": "not_tested"} for k in names}
    mode = env.get("YT_MODE", "dry_run")
    with (
        httpx.Client(timeout=45, follow_redirects=False) as client,
        Database(load_config().database_path) as db,
    ):
        api = YouTube(client)
        try:
            pkg = validate(args.root, args.video, args.audio, db)
            choices = json.loads(env.get("YT_CHOICES") or "{}")
            if mode not in {"dry_run", "auth_check", "private_stage", "schedule", "publish"}:
                raise PublicationError("invalid_mode")
            intended = (
                choices.get("intent", "private_stage")
                if mode in {"dry_run", "auth_check"}
                else mode
            )
            if intended == "schedule" and env.get("YT_SLOTS"):
                history = []
                for row in db.query("SELECT payload FROM production_status"):
                    for receipt in json.loads(row["payload"]).get("publications", {}).values():
                        if receipt.get("status") in {"published", "scheduled"}:
                            history.append(
                                datetime.fromisoformat(
                                    receipt.get("publish_at") or receipt["confirmed_at"]
                                )
                            )
                slot = next_slot(json.loads(env["YT_SLOTS"]), history, datetime.now(UTC))
                if choices.get("publish_at") and schedule(choices["publish_at"]) != schedule(slot):
                    raise PublicationError("schedule_outside_next_available_slot")
                choices["publish_at"] = slot
            d = decision(pkg, intended, env.get("YT_CHANNEL_ID", ""), choices)
            report.update(mode=mode, bytes=(args.root / "short.mp4").stat().st_size)
            execute(
                pkg,
                args.root,
                db,
                api,
                mode,
                d,
                env.get("YT_APPROVAL"),
                env,
                report,
                lambda db: sync("save", db),
            )
        except Exception as e:
            report.update(
                status="failed",
                error=str(e) if isinstance(e, PublicationError) else type(e).__name__,
            )
        finally:
            report.update(
                seconds=time.monotonic() - started,
                requests=api.calls,
                insert_attempts=api.inserts,
                retries=api.retries,
            )
            for name in names:
                write(args.out / (name + ".json"), report[name])
            write(
                args.out / "sanitized_upload_log.json",
                {
                    k: report.get(k)
                    for k in ["mode", "status", "error", "requests", "insert_attempts", "retries"]
                },
            )
            write(args.out / "publication_report.json", report)
            (args.out / "execution.log").write_text(report["status"])
            (args.out / "report.html").write_text(
                "<meta charset=utf-8><h1>Publication review</h1><pre>"
                + html.escape(json.dumps(report, indent=2))
                + "</pre>"
            )
    if report["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
