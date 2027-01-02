"""Sequential, isolated CPU stages sharing the same restored SQLite database."""

import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from core.config import load_config
from database.connection import Database
from scripts.run_phase3 import priority
from scripts.run_phase6 import cover_labels, rank_mobile_detail, rights, validate
from storytelling.content import (
    bibliography_only,
    omitted_actions,
    retained_findings,
    scope_problem,
    stronger_than_evidence,
)
from storytelling.development import (
    cadence_edits,
    clipped_modifiers,
    evidence_cut,
    exhausted_payoff,
    narrative_order,
    overreach_edits,
    pending_edits,
    tighten_links,
)
from storytelling.integrity import check_handoff, digest
from storytelling.models import Draft
from storytelling.pipeline import local_failures, merge_repeated_action, split_opening, trim_answer
from topics.evidence import missing_evidence
from topics.package import validate_package
from topics.pipeline import pending_leads


def more_leads(research):
    if not (research / "queue.json").is_file():
        return False

    def read(name):
        return json.loads((research / (name + ".json")).read_text())

    return bool(
        read("queue")
        or pending_leads(read("discovered_topics"), read("assessments"), read("rejected_topics"))
    )


def needs_render(db, video, topic_id):
    """A manifest may have been written before the final encoded handoff failed."""
    if not (video / "video_package.json").is_file():
        return True
    rows = db.query("SELECT payload FROM production_status WHERE topic_id=?", (topic_id,))
    if not rows:
        raise ValueError("unbound video checkpoint")
    prior = json.loads(rows[0]["payload"])
    status = prior.get("video", {}).get("status")
    if status == "video_ready":
        return False  # Existing package still has to pass the full handoff.
    if (
        status in {"video_rendering", "video_deferred", "video_failed"}
        and not prior.get("release")
        and not prior.get("publications")
        and prior.get("audio", {}).get("status") == "audio_ready"
    ):
        return True
    raise ValueError("unsafe or stale video checkpoint")


def check_deferred_audio(db, script):
    """Do not revive a previously unrenderable script that fails a current factual check."""
    ident = script.parent.name
    rows = db.query("SELECT payload FROM production_status WHERE topic_id=?", (ident,))
    if not rows:
        return
    record = json.loads(rows[0]["payload"])
    if record.get("withdrawn_lines"):
        return record["withdrawn_lines"]
    if (
        not script.is_file()
        or record.get("video")
        or record.get("release")
        or record.get("publications")
        or record.get("audio", {}).get("status") != "audio_deferred"
    ):
        return
    package = json.loads(script.read_text())
    check_handoff(package, db)
    brief = package["brief"]
    issues = local_failures(
        Draft.model_validate(package["script"]), brief["claims"], brief["topic"]["primary_subject"]
    )
    material = {
        k: v
        for k, v in issues.items()
        if k.startswith("S")
        and v.startswith(
            (
                "unsupported frequency",
                "unsupported precision",
                "changed qualifier",
                "broadened subject",
            )
        )
    }
    if material:
        record.setdefault("prior_scripts", []).append(
            dict(
                script=record.pop("production_package"),
                audio=record.pop("audio"),
                recut="unverified factual qualifiers",
            )
        )
        record.update(status="script_deferred", withdrawn_lines=material)
        with db.cursor() as cur:
            cur.execute(
                "UPDATE production_status SET status='script_deferred', payload=? WHERE topic_id=? AND payload=?",
                (json.dumps(record), ident, rows[0]["payload"]),
            )
        script.rename(script.with_name("withdrawn_script.json"))
        return material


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
                for field in (
                    "requests",
                    "tokens",
                    "charged_or_reserved_tokens",
                    "by_provider",
                    "attempts",
                    "cache_hits",
                )
                if field in usage
            }
    if history:
        ledger.write_text(json.dumps(history, indent=2))
    return sum(m["requests"] for m in history.values()), sum(
        m["charged_or_reserved_tokens"] for m in history.values()
    )


# One priority edit and two optional corrections share a validation envelope.
# Fixed total, including failed requests. Reserve a draft, an independent
# review and a bounded correction for each of the two optional recoveries.
HISTORICAL_CALLS = 30
HISTORICAL_TOKENS = 84000
OPTIONAL_CALLS = 6
OPTIONAL_TOKENS = 16500


def resume_outage(story, revision, path):
    audit = revision.get("corrective_audit")
    ledger = story / "usage_history.json"
    if not audit or not ledger.is_file():
        return False
    history = json.loads(ledger.read_text())
    events = [e for item in history.values() for e in item.get("attempts", [])]
    if not events or not (
        events[-1].get("provider") == "gemini"
        and events[-1].get("status") == 503
        and events[-1].get("reported_tokens") is None
    ):
        return False
    audit["additional_tokens"] = max(
        0, HISTORICAL_TOKENS - 2 * OPTIONAL_TOKENS - revision["token_limit"]
    )
    audit["transfer_reason"] = (
        "Unmetered Gemini 503, preserved reservation, using configured Groq fallback"
    )
    path.write_text(json.dumps(revision, indent=2))
    return True


def reserve_final_audit(db, revision, path):
    """Budget a single correction of a withdrawn draft without renewing its token cap."""
    if revision["request_limit"] != 12:
        return
    rows = db.query(
        "SELECT payload FROM production_status WHERE topic_id=? AND status='script_deferred'",
        (revision["topic_id"],),
    )
    if not rows:
        return
    old = json.loads(rows[0]["payload"])
    if (
        old.get("av_origin") == revision["source_run"]
        and old.get("audience_story")
        and not old.get("release")
        and not old.get("publications")
    ):
        ledger = path.parent / "phase3" / "story" / "usage_history.json"
        if ledger.is_file():
            events = [
                e
                for group in json.loads(ledger.read_text()).values()
                for e in group.get("attempts", [])
            ]
            affected_runs = {
                e.get("workflow")
                for e in events
                if e.get("schema") == "ViewerReview"
                and e.get("provider_code") == "json_validate_failed"
            }
            if len(affected_runs) >= 2 and (audit := revision.get("corrective_audit")):
                # A second strict-schema failure uses one of the two optional
                # historical slots for the alternate reader protocol. The
                # 84k aggregate and the request count stay fixed across resumes.
                audit["reassigned_slot"] = dict(
                    reason="Two separate rejected review grammars, use JSON with local closed-schema validation.",
                    ceiling=OPTIONAL_TOKENS,
                )
                path.write_text(json.dumps(revision, indent=2))
                return
            if affected_runs and not revision.get("corrective_audit"):
                # Use the remaining historical audit allocation, with both
                # optional recoveries still reserved. Retain every charge.
                revision["corrective_audit"] = dict(
                    max_requests=HISTORICAL_CALLS - 2 * OPTIONAL_CALLS - revision["request_limit"],
                    additional_tokens=HISTORICAL_TOKENS
                    - 2 * OPTIONAL_TOKENS
                    - revision["token_limit"],
                    reason="Unmetered reader failure. One bounded correction from the existing historical audit pool.",
                )
                path.write_text(json.dumps(revision, indent=2))
                return
    if (
        old.get("av_origin") != revision["source_run"]
        or not old.get("scope_evidence")
        or not old.get("prior_scripts")
        or old.get("release")
        or old.get("publications")
    ):
        return
    if audit := revision.get("corrective_audit"):
        if old.get("repair_scope") and old.get("declined_audit") and not audit.get("withdrawal"):
            # The rendered review, not a provider error, exposed a changed comparison.
            # Use only the remaining pool. Repeated resumes never renew this amount.
            audit.update(
                withdrawal=old["repair_scope"],
                max_requests=HISTORICAL_CALLS - 2 * OPTIONAL_CALLS - revision["request_limit"],
                additional_tokens=HISTORICAL_TOKENS - 2 * OPTIONAL_TOKENS - revision["token_limit"],
            )
            path.write_text(json.dumps(revision, indent=2))
        return
    decisions = old.get("review_0", {}).get("decisions", [])
    if not decisions or any(
        d["supported"] for d in decisions if d["assertion_id"].startswith(("C", "S"))
    ):
        return
    revision["corrective_audit"] = dict(
        max_requests=3,
        additional_tokens=0,
        reason="Withdrawn review cut, independent audit rejected every line and claim. Rebuild from distinct verified evidence.",
    )
    path.write_text(json.dumps(revision, indent=2))


def stage_recut(root, db, ident, old, current, reason, *, measured=False):
    """Archive the exact reviewed source before rebuilding all dependent stages."""
    check_handoff(old["production_package"], db)
    story = root / "phase3" / "story"
    story_spend(story)
    old.setdefault("prior_scripts", []).append(
        dict(
            script=old.pop("production_package"),
            recut=reason,
            measured=measured,
            **{key: old.pop(key) for key in ("video", "audio", "release") if key in old},
        )
    )
    old["status"] = "script_deferred"
    if current is None:
        old.pop("draft", None)
    else:
        old["draft"] = current.model_dump()
    old.get("bindings", {}).pop("draft", None)
    archive = root.parent / "data" / "before-recut" / ident
    archive.mkdir(parents=True, exist_ok=True)
    if any(archive.iterdir()):
        earlier = archive.parent / (ident + "-" + str(len(old["prior_scripts"]) - 1))
        archive.rename(earlier)
        archive.mkdir()
    paths = [
        story / ident / "production_package.json",
        root / "phase4" / ident,
        root / "video" / ident,
    ]
    if "release" in old["prior_scripts"][-1]:
        paths.extend([root / "release", root / "publication", root / "chosen.txt"])
    for path in paths:
        if path.exists():
            path.rename(archive / (path.parent.name + "-" + path.name))
    # The previous approval is withdrawn. Only PCM matching the exact model,
    # segment checksum and delivery may be reused after a new script review.
    recovered = archive / ("phase4-" + ident)
    manifest = recovered / "audio_production_package.json"
    source = recovered / "source.wav"
    if current and manifest.is_file() and source.is_file():
        saved = json.loads(manifest.read_text())
        if old["prior_scripts"][-1].get("audio", {}).get("seal") == digest(saved):
            dest = root / "phase4" / ident
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest / "prior_audio.wav")
            (dest / "prior_audio.json").write_text(
                json.dumps(
                    dict(
                        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        synthesis={
                            k: v for k, v in saved["voice"].items() if k != "delivery_digest"
                        },
                        segments=saved["segments"],
                    )
                )
            )
    with db.cursor() as c:
        c.execute(
            "UPDATE production_status SET status='script_deferred',payload=? WHERE topic_id=?",
            (json.dumps(old), ident),
        )


def preserve_unedited_review(db, ident, original, metrics):
    """A provider outage while polishing cannot approve an edit or destroy the prior cut."""
    if metrics.get("failed_stage") != "review_0" or metrics.get("failure_category") not in (
        [
            "timeout",
            "transport",
            "rate_limit",
            "http",
            "budget",
            "json",
            "missing_data",
            "truncation",
            "schema",
            "model_http",
            "model_response",
        ]
    ):
        return
    row = db.query(
        "SELECT payload FROM production_status WHERE topic_id=? AND status='script_deferred'",
        (ident,),
    )
    if not row:
        return
    failed = json.loads(row[0]["payload"])
    prior = json.loads(original)
    history = failed.get("prior_scripts", [])
    if (
        failed.get("publications")
        or prior.get("release", {}).get("status") != "review_required"
        or not history
        or not history[-1].get("recut")
        or history[-1].get("script") != prior["production_package"]
        or failed.get("review_0") != prior.get("review_0")
    ):
        return
    prior["unavailable_edit"] = dict(
        run=metrics["billing_run"],
        failure=metrics["failure_category"],
        requests=metrics["groq"]["requests"],
        charged_or_reserved_tokens=metrics["groq"]["charged_or_reserved_tokens"],
    )
    with db.cursor() as c:
        c.execute(
            "UPDATE production_status SET status='script_ready',payload=? WHERE topic_id=? AND payload=?",
            (json.dumps(prior), ident, row[0]["payload"]),
        )


def lost_activity(saved, folder):
    """A recut may have lost all its previously licensed cutaways to one invalid link."""
    media = saved["production_package"]["brief"]["media"]
    if saved.get("rebound_activity") or any(m.get("activity_claims") for m in media.values()):
        return False
    earlier = {
        m["content_sha256"]
        for old in saved.get("prior_scripts", [])
        for m in old.get("script", {}).get("brief", {}).get("media", {}).values()
        if m.get("activity_claims") and m.get("content_sha256")
    }
    for clip in saved.get("activity_pass", {}).get("clips", []):
        if clip.get("content_sha256") not in earlier:
            continue
        path = (folder / clip["artifact_path"]).resolve()
        if (
            path.is_relative_to(folder.resolve())
            and path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == clip["content_sha256"]
        ):
            return True
    return False


def correction_window(audit, previous_calls, previous_cost, calls, remaining):
    """One narrowly scoped post-inspection check, cumulative across runner restarts."""
    used = previous_calls - audit["requests"]
    cost = previous_cost - audit["charged_or_reserved"]
    if min(used, cost) < 0:
        raise ValueError("Post-inspection ledger lost its prior charges")
    return max(0, min(3 - used, calls)), max(0, min(7200 - cost, remaining + 6000))


def reopen_defective_draft(root, db, interrupted=None):
    """Reopen only a matching, unpublished draft with a demonstrable defect."""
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
    if (
        interrupted
        and previous.get("editorial_plan")
        and old.get("audio", {}).get("status") == "audio_deferred"
        and not old.get("video")
        and not old.get("release")
        and not old.get("source_revision")
    ):
        from storytelling.storyboard import story_conflicts

        claims = previous["brief"]["claims"]
        unsupported = [k for k, c in claims.items() if stronger_than_evidence(c)]
        defects = story_conflicts(draft, claims, previous["story_profile"])
        if unsupported:
            # A new premise can invalidate even the outline and its shot cues.
            # Use archived source paragraphs and a new independent decision.
            old["source_revision"] = dict(rejected=unsupported, lines=defects)
            old["replace_references"] = True
            for name in list(old):
                if name in {
                    "audience_story",
                    "enriched",
                    "revised_evidence",
                    "planning_edit",
                    "repair_scope",
                } or name.startswith(("review_", "phrasing_")):
                    old.pop(name)
                    old.get("bindings", {}).pop(name, None)
            stage_recut(
                root, db, ident, old, None, "unsupported inference from reported observations"
            )
            return
        if defects and not old.get("line_revision"):
            old.update(line_revision=True, repair_scope=defects)
            stage_recut(root, db, ident, old, draft, "unsupported behavior or event detail")
            return
    if (
        interrupted
        and previous.get("editorial_plan")
        and previous.get("story_profile", {}).get("format") == "chronology"
        and old.get("video", {}).get("status") == "video_deferred"
        and not old.get("release")
        and not old.get("corrected_coordination")
    ):
        from storytelling.storyboard import AudienceStory, coordination_edit

        story_plan = (
            AudienceStory.model_validate(old["audience_story"])
            if old.get("audience_story")
            else None
        )
        current = coordination_edit(draft, previous["brief"]["claims"], story_plan)
        if current:
            old.update(corrected_coordination=True, line_revision=True)
            stage_recut(
                root,
                db,
                ident,
                old,
                current,
                "unsupported personal action in a coordinated response",
            )
            return
    if (
        interrupted
        and previous.get("editorial_plan")
        and old.get("video", {}).get("status") == "video_deferred"
        and not old.get("release")
        and not old.get("paragraph_revision")
    ):
        from storytelling.storyboard import copied_paragraphs

        defects = copied_paragraphs(draft, previous["brief"]["claims"])
        if len(defects) >= 2 and len(defects) * 2 >= len(draft.segments):
            # The entire body was concatenated fact cards, leaving no usable
            # beat-level direction. Retain the original seal and ledger.
            old["paragraph_revision"] = dict(defects=defects, writer=old.pop("audience_story"))
            for key in list(old.get("bindings", {})):
                if key in {"audience_story", "planning_edit"} or key.startswith(
                    ("review_", "phrasing_")
                ):
                    old.pop(key, None)
                    old["bindings"].pop(key)
            stage_recut(root, db, ident, old, None, "copied research paragraphs")
            return
    if previous.get("story_profile"):
        audio = root / "phase4" / ident
        if interrupted and (
            old.get("video")
            or old.get("release")
            or old.get("audio", {}).get("status") != "audio_deferred"
            or (audio / "duration_issue.json").exists()
        ):
            return
        current = Draft.model_validate(previous["script"])
        facts = previous["brief"]["claims"]
        error = old.get("audio", {}).get("reason", "")
        if (
            interrupted
            and old.get("planning_edit")
            and not old.get("restored_actions")
            and (restored := evidence_cut(draft, current, facts))
        ):
            old.update(restored_actions=True)
            stage_recut(root, db, ident, old, restored, "unsupported elaboration in a timing edit")
            return
        issues = cadence_edits(current, facts) or overreach_edits(current, facts, error)
        if (
            not interrupted
            and not old.get("term_audit")
            and (terms := clipped_modifiers(current, facts))
        ):
            calls, charge = story_spend(story.parent)
            old.update(
                repair_scope=terms,
                line_revision=True,
                term_audit=dict(requests=calls, charged_or_reserved=charge),
            )
        elif not interrupted and lost_activity(old, story):
            old.update(rebound_activity=True, line_revision=True)
        elif (
            interrupted
            and issues
            and previous["story_profile"]["format"] == "chronology"
            and not old.get("action_recovery")
            and omitted_actions(story / "expanded_claims.json")
        ):
            old.update(action_recovery=True, develop_story=True)
        elif (
            not old.get("passage_recovery")
            and "revised_evidence" not in old
            and not old.get("scope_patch")
            and exhausted_payoff(current, facts)
        ):
            old.update(expand_story=True, develop_story=True)
        elif issues and not old.get("line_revision"):
            old.update(repair_scope=issues, line_revision=True)
        elif (
            previous["story_profile"]["format"] == "chronology"
            and not old.get("order_edit")
            and (edit := narrative_order(current, facts)) != current
        ):
            current = edit
            old.update(order_edit=True, line_revision=True)
        elif interrupted and not old.get("link_edit") and not old.get("measured_duration"):
            edit = tighten_links(current, facts)
            if edit == current:
                return
            current = edit
            old.update(link_edit=True, line_revision=True)
        elif not interrupted and "source_qualifiers" not in old:
            issues, edits = pending_edits(current, facts)
            if not issues:
                return
            old.update(repair_scope=issues, source_qualifiers=edits)
        else:
            return
        timing = None
        if not interrupted:
            pkg = validate(root / "release", root / "video" / ident, audio, db)
            if pkg.get("human_review", {}).get("status") != "NOT TESTED":
                return
            timing = json.loads((audio / "audio_production_package.json").read_text())
        elif (audio / "prior_audio.json").is_file() and (
            audio / "master-checkpoint.json"
        ).is_file():
            checkpoint = json.loads((audio / "master-checkpoint.json").read_text())
            segments = (audio / "audio_segments.json").read_bytes()
            voice = json.loads((audio / "prior_audio.json").read_text())["synthesis"]
            voice["delivery_digest"] = digest(
                json.loads((audio / "delivery_plan.json").read_text())
            )
            if checkpoint["segments_digest"] == hashlib.sha256(segments).hexdigest() and checkpoint[
                "identity"
            ] == digest([previous["narration"], voice]):
                timing = dict(segments=json.loads(segments), voice=voice)
        reason = "factual scope or event attribution in review draft"
        if old.get("link_edit"):
            reason = "repeated action or incomplete subject in adjacent beats"
        if old.get("order_edit"):
            reason = "earlier action or ongoing condition presented as a later event"
        if old.get("term_audit"):
            reason = "a rate of change was presented as a property of the subject"
        if old.get("rebound_activity"):
            reason = "previously verified contextual media lost during a recut"
        stage_recut(root, db, ident, old, current, reason)
        previous_pcm = (
            root.parent / "data" / "before-recut" / ident / ("phase4-" + ident) / "source.wav"
        )
        if timing and previous_pcm.is_file():
            audio.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(previous_pcm, audio / "prior_audio.wav")
            (audio / "prior_audio.json").write_text(
                json.dumps(
                    dict(
                        sha256=hashlib.sha256(previous_pcm.read_bytes()).hexdigest(),
                        segments=timing["segments"],
                        synthesis={
                            k: v for k, v in timing["voice"].items() if k != "delivery_digest"
                        },
                    )
                )
            )
        return
    if (
        interrupted
        and not old.get("release")
        and old.get("video", {}).get("status") == "video_deferred"
    ):
        current = Draft.model_validate(previous["script"])
        if trim_answer(current) == current:
            return
        stage_recut(root, db, ident, old, current, "early answer repeats payoff")
        return
    # An interrupted audio run can carry a script that was approved with
    # older checks. Check that exact draft before resuming its master.
    if not interrupted or (
        not old.get("release")
        and not old.get("video")
        and old.get("audio", {}).get("status") == "audio_deferred"
    ):
        current = Draft.model_validate(previous["script"])
        brief = previous["brief"]
        issues = local_failures(current, brief["claims"], brief["topic"]["primary_subject"])
        overstatements = [
            k
            for k, c in brief["claims"].items()
            if c.get("supporting") and stronger_than_evidence(c)
        ]
        if (
            interrupted
            and old.get("revised_evidence")
            and old.get("prior_scripts")
            and not overstatements
        ):
            claims = old["revised_evidence"]["verified_claims"]
            results = retained_findings(
                old["prior_scripts"][-1], claims, root / "research" / "research_results.json"
            )
            if results:
                claims.extend(results)
                outcome_ids = [f"C{len(claims) - i}" for i in range(len(results))]
                end = current.segments[-1]
                end.claim_ids.extend(outcome_ids)
                issues[end.segment_id] = (
                    "Deliver the actual observed outcome in this study, including who and when. Finish on the concrete difference, not a general summary. No invented mechanism or size."
                )
                failed, _, reason = old.get("audio", {}).get("reason", "").partition(":")
                for line in current.segments[1:-1]:
                    if line.segment_id == failed and "transcribed as" in reason:
                        line.claim_ids.extend(outcome_ids)
                        issues[failed] = (
                            "This line failed speech verification. Invite the listener to predict the outcome in a short imperative sentence without revealing it. Rephrase completely."
                        )
                    elif line.text.lower().startswith("every single "):
                        issues[line.segment_id] = (
                            "Make this a brief reveal. State what was identical in every case without repetition or jargon."
                        )
                    elif line is current.segments[1] and "study" in line.text.lower():
                        issues[line.segment_id] = (
                            "Set up the study without giving away the reveal. Explain the task in simple language."
                        )
        if issues or overstatements:
            # Revoke a proven defective review before calling any provider. Preserve
            # its evidence and spend, never its eligibility or dependent media.
            story_spend(story.parent)
            old.setdefault("prior_scripts", []).append(
                dict(
                    script=previous,
                    issues=issues,
                    replace_claims=overstatements,
                    **{k: old.pop(k) for k in ("audio", "video", "release") if k in old},
                )
            )
            old.pop("production_package")
            old["status"] = "script_deferred"
            if overstatements:
                # A faulty underlying claim cannot be repaired by paraphrasing
                # the narration. Reuse the archived article, not the conclusion.
                old.update(replace_references=True)
                for key in ("enriched", "draft", "revised_evidence", "repair_scope"):
                    old.pop(key, None)
            else:
                old.update(draft=current.model_dump(), repair_scope=issues)
            old.get("bindings", {}).pop("draft", None)
            with db.cursor() as c:
                c.execute(
                    "UPDATE production_status SET status='script_deferred',payload=? WHERE topic_id=?",
                    (json.dumps(old), ident),
                )
            # The immutable prior run retains the files. Exclude its outputs
            # from the new artifact, including any stale word timing or receipt.
            archive = root.parent / "data" / "review-revoked" / ident
            archive.mkdir(parents=True, exist_ok=True)
            paths = [source, root / "phase4" / ident, root / "video" / ident]
            if not interrupted:
                paths.extend([chosen, root / "release", root / "publication"])
            for path in paths:
                if path.exists():
                    path.rename(archive / (path.parent.name + "-" + path.name))
            return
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
    if (
        not references
        and merge_repeated_action(current) != current
        and not (old.get("av_origin") or old.get("unavailable_edit"))
        and not any(v.get("recut") for v in old.get("prior_scripts", []))
        and not (root / "hybrid_baseline.json").exists()
        and not (root / "prior_research").exists()
    ):
        # For an optional editorial change use at most one remaining review.
        # A release with human decisions or a receipt must never be reopened here.
        pkg = validate(root / "release", root / "video" / ident, root / "phase4" / ident, db)
        usage = json.loads((root / "research" / "performance.json").read_text())["groq"]
        calls, cost = story_spend(story.parent)
        if (
            pkg.get("human_review", {}).get("status") == "NOT TESTED"
            and calls + usage["requests"] < 37
            and cost + usage["charged_or_reserved_tokens"] < 75000 - 1000
        ):
            stage_recut(root, db, ident, old, current, "consecutive repetition of the same action")
            return rows[0]["payload"]
        return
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


def upgrade_review(root, db, prior):
    """Start a single separately metered revision of an unpublished legacy review.

    The original Actions archive remains immutable. Never inherit a rendered file, script
    approval or publication decision into the revision. Reject repeated imports.
    """
    if not prior.isdigit() or (root / "av_revision.json").exists():
        raise ValueError("use resume for an existing revision")
    research = root / "research"
    chosen = root / "chosen.txt"
    old_choice = (
        chosen if chosen.exists() else root / "before_opening_repair" / "outputs-chosen.txt"
    )
    ident = old_choice.read_text().strip()
    if not ident.isalnum():
        raise ValueError("invalid topic identifier")
    pkg = json.loads((research / "topic_packages" / (ident + ".json")).read_text())
    pkg["accepted_media"] = [a for a in pkg["accepted_media"] if a.get("license_url")]
    validate_package(pkg)
    fingerprint = hashlib.sha256(json.dumps(pkg, sort_keys=True).encode()).hexdigest()
    rows = db.query(
        "SELECT p.status,p.payload,t.state FROM production_status p JOIN topics t ON t.topic_id=p.topic_id WHERE p.topic_id=?",
        (ident,),
    )
    if len(rows) != 1 or pkg["topic"]["topic_id"] != ident:
        raise ValueError("unrecognized historical production")
    row = rows[0]
    old = json.loads(row["payload"])
    release = old.get("release", {})
    recovery = row["status"] == "script_deferred" and old.get("revised_evidence") and not release
    if (
        old.get("publications")
        or "av_history" in old
        or old.get("fingerprint") != fingerprint
        or row["state"] == "published"
        or not (
            recovery
            or (
                row["status"] == "script_ready"
                and release.get("status") == "review_required"
                and release.get("run_id") == prior
            )
        )
    ):
        raise ValueError("stale, already revised, published or ineligible production")
    if not recovery:
        validate(root / "release", root / "video" / ident, root / "phase4" / ident, db)
    story = root / "phase3" / "story"
    story_spend(story)
    baseline = dict(
        source_run=prior,
        topic_id=ident,
        history=json.loads((story / "usage_history.json").read_text()),
        request_limit=OPTIONAL_CALLS if recovery else 12,
        token_limit=OPTIONAL_TOKENS if recovery else 35000,
    )
    # Keep the previous payload, source run and claim decisions, including deferred history.
    new = {
        k: old[k]
        for k in (
            "fingerprint",
            "hybrid_expansion",
            "enriched",
            "revised_evidence",
            "scope_revision",
            "literal_repair",
            "revocations",
        )
        if k in old
    }
    new.update(
        status="script_deferred",
        av_history=old,
        expand_story=not recovery and len(new.get("enriched") or pkg["verified_claims"]) < 4,
        av_origin=prior,
    )
    # Exclude superseded media, scripts, receipts and active ledgers from this run's outputs.
    archive = root.parent / "data" / "previous-review" / prior
    archive.mkdir(parents=True, exist_ok=False)
    for name in (
        "phase3",
        "phase4",
        "video",
        "release",
        "publication",
        "chosen.txt",
        "before_answer_repair",
        "before_opening_repair",
        "pipeline_summary.json",
    ):
        src = root / name
        if src.exists():
            src.rename(archive / name)
    (root / "av_revision.json").write_text(json.dumps(baseline, indent=2))
    if os.getenv("CONTENTMAKER_DIRECTION") == "1" and not recovery:
        # Carry only approved immutable source files across the cut. Validate
        # the origin, rights and applicability again on the edited timeline.
        original = archive / "phase3" / "story" / ident
        for key in ("event_photos", "activity_pass"):
            if not old.get(key):
                continue
            assets = old[key] if key == "event_photos" else old[key]["clips"]
            for asset in assets:
                source = (original / asset["artifact_path"]).resolve()
                if (
                    source.is_relative_to((original / "media").resolve())
                    and source.is_file()
                    and hashlib.sha256(source.read_bytes()).hexdigest() == asset["content_sha256"]
                ):
                    target = story / ident / source.relative_to(original.resolve())
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
            new[key] = old[key]
    with db.cursor() as cur:
        cur.execute(
            "UPDATE production_status SET status='script_deferred',payload=? WHERE topic_id=?",
            (json.dumps(new), ident),
        )


def refresh_cover(root, db):
    """Rebuild only the affected visuals of an unreviewed cut, retaining its audio."""
    from PIL import Image

    from scripts.run_phase5 import media_path
    from scripts.shots import active_photo, screen_photo, screen_products

    path = root / "release" / "publishing_package.json"
    if not path.is_file():
        return
    pkg = json.loads(path.read_text())
    if (
        pkg.get("copy_version") != 6
        or pkg.get("status") != "review_required"
        or pkg.get("human_review", {}).get("status") != "NOT TESTED"
    ):
        return
    duplicate = not pkg.get("cover_version") and len({c["label"] for c in pkg["thumbnails"]}) == 1
    topic = pkg["topic_id"]
    if not topic.isalnum() or (root / "chosen.txt").read_text().strip() != topic:
        return
    audio = root / "phase4" / topic
    video = root / "video" / topic
    script = json.loads((audio / "input_production_package.json").read_text())
    media = script["brief"]["media"]
    products = screen_products(media, script["narration"])
    long_form = bool(script.get("story_profile"))
    if not duplicate and not products and not long_form:
        return
    validate(path.parent, video, audio, db)
    old = json.loads(
        db.query("SELECT payload FROM production_status WHERE topic_id=?", (topic,))[0]["payload"]
    )
    if old.get("publications"):
        return
    selections = json.loads((video / "video_package.json").read_text()).get("selections", [])
    reframe = products and any(
        s.get("depiction") != "direct"
        and screen_photo(media[s["media_id"]])
        and not s.get("display_focus")
        for s in selections
    )
    if long_form and not reframe:
        # Inspect only sources actually used in the approved edit. A release
        # that already applied this crop remains reusable without re-encoding.
        photos = {
            s["media_id"]
            for s in selections
            if s.get("kind") == "image" and not s.get("source_matte_removed")
        }
        for mid in photos:
            with Image.open(media_path(root / "phase3" / "story" / topic, media[mid])) as image:
                if active_photo(image).size != image.size:
                    reframe = True
                    break
    rerank = (
        long_form
        and pkg.get("cover_version") == 2
        and rank_mobile_detail(pkg["thumbnails"], path.parent)["file"] != pkg["thumbnail"]
    )
    if (
        not reframe
        and not rerank
        and (not duplicate or len(cover_labels(script, pkg["metadata"])) < 2)
    ):
        return
    old.setdefault("prior_releases", []).append(old.pop("release"))
    archive = root.parent / "data" / "before-cover" / topic
    archive.mkdir(parents=True)
    path.parent.rename(archive / "release")
    if (root / "publication").exists():
        (root / "publication").rename(archive / "publication")
    if reframe:
        old.setdefault("prior_videos", []).append(old.pop("video"))
        video.rename(archive / "video")
    with db.cursor() as cur:
        cur.execute(
            "UPDATE production_status SET payload=? WHERE topic_id=?", (json.dumps(old), topic)
        )


def prepare_duration_edit(root, db, ident):
    """Withdraw an out-of-window master once, retaining its exact reviewed script and PCM."""
    audio = root / "phase4" / ident
    problem = audio / "duration_issue.json"
    if not problem.is_file():
        return False
    data = json.loads(problem.read_text())
    row = db.query(
        "SELECT payload FROM production_status WHERE topic_id=? AND status='script_ready'", (ident,)
    )
    if not row:
        return False
    old = json.loads(row[0]["payload"])
    p = old["production_package"]
    if (
        not p.get("story_profile")
        or data["source_digest"] != digest(p)
        or old.get("measured_duration")
        or old.get("publications")
        or old.get("release")
        or old.get("video")
        or old.get("audio", {}).get("status") != "audio_deferred"
    ):
        return False
    from core.review import require_duration

    try:
        require_duration(data["seconds"])
    except ValueError:
        old["measured_duration"] = data["seconds"]
        stage_recut(
            root,
            db,
            ident,
            old,
            Draft.model_validate(p["script"]),
            "measured duration outside production window",
            measured=True,
        )
        previous = root.parent / "data" / "before-recut" / ident / ("phase4-" + ident)
        audio.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(previous / "duration_issue.json", audio / "prior_audio.json")
        shutil.copyfile(previous / "source.wav", audio / "prior_audio.wav")
        return True
    return False


def main():
    os.environ["CONTENTMAKER_REVIEW_DRAFT"] = "1"
    root = Path("outputs")
    research = root / "research"
    release = root / "release"
    summary = {}
    queue = research / "queue.json"
    long_form = queue.exists() or (
        not (research / "performance.json").exists()
        and not list(research.glob("topic_packages/*.json"))
    )
    if long_form:
        os.environ["CONTENTMAKER_STORY"] = "1"
    ledger = root / "stage_history.json"
    history = json.loads(ledger.read_text()) if ledger.is_file() else []

    def stage(name, *args):
        start = time.monotonic()
        passed = False
        try:
            subprocess.run(
                [sys.executable, "-m", "scripts.run_" + name, *map(str, args)], check=True
            )
            passed = True
        finally:
            if name == "phase3":
                story_spend(root / "phase3" / "story")
            elapsed = time.monotonic() - start
            history.append(
                dict(
                    stage=name,
                    seconds=elapsed,
                    success=passed,
                    peak_child_rss_mib_so_far=round(
                        resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
                        / (1024**2 if sys.platform == "darwin" else 1024),
                        1,
                    ),
                    workflow=os.getenv("GITHUB_RUN_ID"),
                    topic=os.getenv("STORY_BILLING_SUFFIX") if name != "phase2" else None,
                )
            )
            ledger.write_text(json.dumps(history, indent=2))
            summary[name] = summary.get(name, 0) + elapsed
            (root / "pipeline_summary.json").write_text(json.dumps(summary, indent=2))

    root.mkdir(exist_ok=True)
    story = root / "phase3" / "story"
    revision_path = root / "av_revision.json"
    if os.getenv("AV_UPGRADE") == "1":
        with Database(load_config().database_path) as db:
            upgrade_review(root, db, os.environ["SOURCE_RUN"])
    revision = json.loads(revision_path.read_text()) if revision_path.is_file() else None
    optional_source = None
    resumed_topic = None
    if os.getenv("HYBRID_RECOVERY") == "1" and (root / "chosen.txt").exists():
        resumed_topic = (root / "chosen.txt").read_text().strip()
        with Database(load_config().database_path) as db:
            optional_source = reopen_defective_draft(root, db)
            refresh_cover(root, db)
    if revision and os.getenv("HYBRID_RECOVERY") == "1":
        with Database(load_config().database_path) as db:
            reserve_final_audit(db, revision, revision_path)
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
        and not revision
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

    def next_research():
        previous_calls, cost = story_spend(story)
        # The initial assessment for this batch belongs to the common pool.
        # No topic has been selected for the next production attempt yet.
        os.environ.pop("STORY_BILLING_SUFFIX", None)
        os.environ.pop("STORY_EDIT_SUFFIX", None)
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
            1 if long_form else 2,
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

    if not list(research.glob("topic_packages/*.json")) and (
        not (research / "performance.json").exists() or more_leads(research)
    ):
        next_research()
    if not long_form and not revision and os.getenv("CATEGORY", "all") == "all":
        with Database(load_config().database_path) as db:
            inventory(db, research)
    if not list(research.glob("topic_packages/*.json")):
        summary["status"] = "NO_SELECTION"
        (root / "pipeline_summary.json").write_text(json.dumps(summary, indent=2))
        raise SystemExit("NO_SELECTION: see research/rejected_topics.json")
    story = root / "phase3" / "story"
    candidates = sorted(research.glob("topic_packages/*.json"), key=priority, reverse=True)
    if long_form and os.getenv("HYBRID_RECOVERY") == "1" and not resumed_topic:
        # A replacement cut can fail between withdrawing chosen.txt and saving
        # its new script. Prefer that edit to re-running another failed master.
        with Database(load_config().database_path) as db:
            edits = {
                r["topic_id"]
                for r in db.query("""
                SELECT topic_id FROM production_status WHERE (
                    status='script_deferred' OR (
                        status='script_ready' AND json_extract(payload,'$.audio.status')='audio_deferred'
                    )
                )
                AND json_extract(payload,'$.develop_story')=1
                AND json_extract(payload,'$.prior_scripts[0].recut') IS NOT NULL
            """)
            }
        resumed_topic = next((c.stem for c in candidates if c.stem in edits), None)
    # Recover the selected story first, even if we just withdrew its script.
    # A different, previously deferred candidate might still have a script file.
    candidates.sort(
        key=lambda p: (
            p.stem != resumed_topic,
            not (story / p.stem / "production_package.json").exists(),
        )
    )
    if revision:
        candidates = [c for c in candidates if c.stem == revision["topic_id"]]
    if optional_source:
        candidates = [c for c in candidates if c.stem == resumed_topic]

    def options():
        seen = set()
        for candidate in candidates[:3]:
            seen.add(candidate.stem)
            yield candidate
        while long_form and not revision and len(seen) < 3 and more_leads(research):
            stats = json.loads((research / "performance.json").read_text())
            calls, charge = story_spend(story)
            if (
                stats["full_media_runs"] >= 3
                or stats["research_attempted"] >= 6
                or calls + stats["groq"]["requests"] > 37 - 5
                or charge + stats["groq"]["charged_or_reserved_tokens"] > 75000 - 25000
            ):
                break
            next_research()
            new = [c for c in research.glob("topic_packages/*.json") if c.stem not in seen]
            if not new:
                break
            seen.add(new[0].stem)
            yield new[0]

    for candidate in options():
        script = story / candidate.stem / "production_package.json"
        ident = script.parent.name
        audio = root / "phase4" / ident
        video = root / "video" / ident
        try:
            os.environ["STORY_BILLING_SUFFIX"] = ident
            os.environ.pop("STORY_EDIT_SUFFIX", None)
            if long_form and os.getenv("HYBRID_RECOVERY") == "1":
                with Database(load_config().database_path) as db:
                    if issues := check_deferred_audio(db, script):
                        summary[ident] = issues
                        continue
                    # An interrupted worker may already have a measured master.
                    # Reuse it for a bounded edit instead of rerunning synthesis.
                    if script.exists() and (audio / "duration_issue.json").is_file():
                        if not prepare_duration_edit(root, db, ident):
                            summary[ident] = "Measured edit unavailable or already attempted"
                            continue
                        os.environ["STORY_EDIT_SUFFIX"] = "-duration"
                    elif script.exists():
                        reopen_defective_draft(root, db, ident)
            if not long_form and script.exists() and os.getenv("HYBRID_RECOVERY") == "1":
                with Database(load_config().database_path) as db:
                    reopen_defective_draft(root, db, ident)
            if not script.exists():
                metrics = json.loads((research / "performance.json").read_text())["groq"]
                previous_calls, previous_cost = story_spend(story)
                remaining = 75000 - spent - metrics["charged_or_reserved_tokens"] - previous_cost
                calls = 37 - attempts - metrics["requests"] - previous_calls
                if (
                    long_form
                    and resumed_topic == ident
                    and not revision
                    and not experiment.exists()
                ):
                    with Database(load_config().database_path) as db:
                        rows = db.query(
                            "SELECT payload FROM production_status WHERE topic_id=? AND status='script_deferred'",
                            (ident,),
                        )
                    if rows and (audit := json.loads(rows[0]["payload"]).get("term_audit")):
                        calls, remaining = correction_window(
                            audit, previous_calls, previous_cost, calls, remaining
                        )
                        summary["term_audit"] = dict(
                            prior=audit,
                            additional_ceiling=6000,
                            remaining=remaining,
                            requests_remaining=calls,
                        )
                if experiment.exists():
                    remaining = 35000 - previous_cost
                    calls = 12 - previous_calls
                if revision:
                    remaining = revision["token_limit"] - previous_cost
                    calls = revision["request_limit"] - previous_calls
                    if revision.get("corrective_audit"):
                        if resume_outage(story, revision, revision_path):
                            # Continue via the same provider fallback after a fresh runner restore.
                            os.environ["GEMINI_TASKS"] = "disabled"
                        audit = revision["corrective_audit"]
                        reassigned = OPTIONAL_TOKENS if audit.get("reassigned_slot") else 0
                        if reassigned:
                            os.environ["READER_JSON_RECOVERY"] = "1"
                        calls = min(
                            calls + audit["max_requests"],
                            HISTORICAL_CALLS - 2 * OPTIONAL_CALLS - previous_calls,
                        )
                        remaining = min(
                            remaining + audit["additional_tokens"] + reassigned,
                            HISTORICAL_TOKENS - 2 * OPTIONAL_TOKENS + reassigned - previous_cost,
                        )
                        os.environ["CORRECTIVE_AUDIT"] = "1"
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
                    1 if optional_source else min(calls, 15),
                    *(("--revisions", 0) if optional_source else ()),
                )
            if not (audio / "audio_production_package.json").exists():
                try:
                    stage("phase4", "--input", script, "--run-id", ident)
                except subprocess.CalledProcessError:
                    if not long_form or not (audio / "duration_issue.json").exists():
                        raise
                    stats = json.loads((research / "performance.json").read_text())["groq"]
                    previous_calls, previous_cost = story_spend(story)
                    calls = 37 - stats["requests"] - previous_calls
                    remaining = 75000 - stats["charged_or_reserved_tokens"] - previous_cost
                    if revision:
                        calls = revision["request_limit"] - previous_calls
                        remaining = revision["token_limit"] - previous_cost
                    # The provider client budgets each concrete prompt and its
                    # full completion cap. A fixed 18k estimate excluded short
                    # edits and reviews of previously verified claim sets.
                    if calls < 2 or remaining < 1000:
                        raise
                    with Database(load_config().database_path) as db:
                        if not prepare_duration_edit(root, db, ident):
                            raise
                    os.environ["STORY_EDIT_SUFFIX"] = "-duration"
                    stage(
                        "phase3",
                        "--input",
                        research,
                        "--run-id",
                        "story",
                        "--topic-id",
                        ident,
                        "--request-budget",
                        min(calls, 6),
                        "--token-budget",
                        min(remaining, 35000),
                    )
                    stage("phase4", "--input", script, "--run-id", ident)
            with Database(load_config().database_path) as db:
                render_required = needs_render(db, video, ident)
            if render_required:
                stage("phase5", audio, script.parent, video)
            if (release / "publishing_package.json").exists() and json.loads(
                (release / "publishing_package.json").read_text()
            )["topic_id"] != ident:
                release.rename(root / "superseded-release")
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
            if optional_source and not script.exists() and "phase3" in summary:
                stats = json.loads((script.parent / "performance.json").read_text())
                with Database(load_config().database_path) as db:
                    preserve_unedited_review(db, ident, optional_source, stats)
            summary[ident] = str(exc)
    (root / "pipeline_summary.json").write_text(json.dumps(summary, indent=2))
    raise SystemExit("NO_PRODUCTION_PACKAGE")


if __name__ == "__main__":
    main()
