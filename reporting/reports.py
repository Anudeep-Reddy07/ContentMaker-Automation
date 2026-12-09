"""JSON and self-contained HTML reporting.

All provider- and page-supplied text is escaped before it enters HTML. Previews
are embedded as small base64 JPEGs so a downloaded workflow artifact can be
opened without a server.
"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any

from core.schemas import MediaCandidate, RunReport
from media.licensing import normalize_license_for_display

MAX_REJECTED_IN_HTML = 40
THUMB_MAX_EDGE = 320


def candidate_thumbnail_b64(path: Path | str | None, max_edge: int = THUMB_MAX_EDGE) -> str | None:
    """Small JPEG preview as base64 (no data URI prefix)."""
    if not path:
        return None
    path = Path(path)
    if not path.exists():
        return None
    try:
        from PIL import Image

        with Image.open(path) as image:
            rgb = image.convert("RGB")
            rgb.thumbnail((max_edge, max_edge))
            buffer = io.BytesIO()
            rgb.save(buffer, format="JPEG", quality=72, optimize=True)
        return base64.b64encode(buffer.getvalue()).decode("ascii")
    except Exception:
        return None


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=str, ensure_ascii=False), encoding="utf-8"
    )


def write_reports(run_dir: Path, report: RunReport) -> dict[str, Path]:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = json.loads(report.model_dump_json())

    paths = {
        "report_json": run_dir / "report.json",
        "accepted": run_dir / "accepted_media.json",
        "rejected": run_dir / "rejected_media.json",
        "uncertain": run_dir / "uncertain_media.json",
        "provider_stats": run_dir / "provider_stats.json",
        "performance": run_dir / "performance.json",
    }
    write_json(paths["report_json"], payload)
    write_json(paths["accepted"], [_candidate_dict(c) for c in report.accepted])
    write_json(paths["rejected"], [_candidate_dict(c) for c in report.rejected])
    write_json(paths["uncertain"], [_candidate_dict(c) for c in report.uncertain])
    write_json(paths["provider_stats"], [s.model_dump() for s in report.provider_stats])
    write_json(paths["performance"], report.performance.model_dump(mode="json"))

    html_path = run_dir / "report.html"
    html_path.write_text(render_html(report), encoding="utf-8")
    paths["report_html"] = html_path
    return paths


def _candidate_dict(candidate: MediaCandidate) -> dict[str, Any]:
    data = json.loads(candidate.model_dump_json())
    data.pop("thumbnail_b64", None)
    return data


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
def _esc(value: Any) -> str:
    if value is None:
        return "<span class='muted'>unknown</span>"
    text = str(value)
    if not text:
        return "<span class='muted'>unknown</span>"
    return html.escape(text)


def _img_tag(b64: str | None, alt: str) -> str:
    if not b64:
        return "<div class='noimg'>no preview</div>"
    return f"<img loading='lazy' src='data:image/jpeg;base64,{b64}' alt='{html.escape(alt)}' />"


def _score_bar(label: str, value: float | None) -> str:
    if value is None:
        return f"<div class='score'><span>{html.escape(label)}</span><em>n/a</em></div>"
    width = max(0.0, min(1.0, float(value))) * 100
    return (
        f"<div class='score'><span>{html.escape(label)}</span>"
        f"<div class='bar'><i style='width:{width:.1f}%'></i></div>"
        f"<em>{float(value):.3f}</em></div>"
    )


def _provenance_badge(candidate: MediaCandidate) -> str:
    if candidate.provenance is None or candidate.provenance.status.value == "not_applicable":
        return ""
    status = candidate.provenance.status.value
    css = {
        "authentic": "ok",
        "relevant_illustration": "warn",
        "generic_context": "warn",
        "unrelated": "bad",
    }.get(status, "muted")
    return f"<span class='badge {css}'>provenance: {html.escape(status)}</span>"


def _subject_badge(candidate: MediaCandidate) -> str:
    status = candidate.subject_status.value
    css = {
        "verified": "ok",
        "uncertain": "warn",
        "mismatch": "bad",
        "not_evaluated": "muted",
    }.get(status, "muted")
    return f"<span class='badge {css}'>subject: {html.escape(status)}</span>"


def _license_cell(candidate: MediaCandidate) -> str:
    name = normalize_license_for_display(candidate.license_name)
    link = candidate.license_url
    label = _esc(name)
    if link and link.startswith(("http://", "https://")):
        label = f"<a href='{html.escape(link)}' rel='noopener nofollow'>{label}</a>"
    return (
        f"{label}<br /><span class='badge {'ok' if candidate.license_status.value == 'verified' else 'bad'}'>"
        f"license {html.escape(candidate.license_status.value)}</span>"
    )


def _candidate_card(candidate: MediaCandidate, *, show_reason: bool = False) -> str:
    previews = ""
    if candidate.frames:
        frames_html = "".join(
            f"<figure><img loading='lazy' src='data:image/jpeg;base64,{f.thumbnail_b64}' "
            f"alt='frame' /><figcaption>{f.timestamp_s:.1f}s</figcaption></figure>"
            for f in candidate.frames
            if f.thumbnail_b64
        )
        previews = f"<div class='frames'>{frames_html}</div>"
    else:
        previews = _img_tag(candidate.thumbnail_b64, candidate.title or "candidate")

    title = candidate.title or candidate.source_page_url or candidate.media_url
    components = "".join(
        _score_bar(label, (candidate.scores.components or {}).get(label))
        for label in (
            "semantic_relevance",
            "subject_accuracy",
            "visual_quality",
            "composition",
            "uniqueness",
        )
    )
    raw = (
        f"<div class='raw'>CLIP cosine: topic {candidate.scores.clip_topic_similarity or 0:.3f}, "
        f"subject {candidate.scores.clip_subject_similarity or 0:.3f}, "
        f"negative {candidate.scores.clip_negative_similarity if candidate.scores.clip_negative_similarity is not None else 'n/a'} "
        f"(raw similarity, not a probability)</div>"
    )
    reason = ""
    if show_reason:
        reason = (
            f"<div class='reason'><strong>Rejection reason:</strong> "
            f"{_esc(candidate.rejection_reason or ', '.join(candidate.rejection_reasons))}"
            f"{'<br /><span class="muted">' + _esc(candidate.decision_detail) + '</span>' if candidate.decision_detail else ''}"
            f"</div>"
        )
    rank = f"<span class='rank'>#{candidate.rank}</span>" if candidate.rank else ""
    return f"""
    <article class='card'>
      <div class='preview'>{previews}</div>
      <div class='body'>
        <h3>{rank} {_esc(title)}</h3>
        <div class='meta'>
          <span class='badge'>provider: {_esc(candidate.provider)}</span>
          <span class='badge'>{_esc(candidate.media_type.value)}</span>
          {_subject_badge(candidate)}
          {_provenance_badge(candidate)}
          <span class='badge'>final: {f"{candidate.final_score:.3f}" if candidate.final_score is not None else "n/a"}</span>
        </div>
        <table class='facts'>
          <tr><th>Source page</th><td>{_link(candidate.source_page_url)}</td></tr>
          <tr><th>Media URL</th><td>{_link(candidate.media_url)}</td></tr>
          <tr><th>License</th><td>{_license_cell(candidate)}</td></tr>
          <tr><th>Attribution</th><td>{_esc(candidate.attribution_text)}</td></tr>
          <tr><th>Creator</th><td>{_esc(candidate.creator)}</td></tr>
          <tr><th>Query</th><td>{_esc(candidate.search_query)}</td></tr>
          <tr><th>Discovered via</th><td>{_esc(candidate.discovery_method.value)}</td></tr>
          <tr><th>Dimensions</th><td>{_esc(candidate.width)} x {_esc(candidate.height)}</td></tr>
          <tr><th>Source date</th><td>{_esc(candidate.date)}</td></tr>
          <tr><th>Provenance</th><td>{_esc(candidate.provenance.detail if candidate.provenance else None)}</td></tr>
          <tr><th>Analysis window</th><td>{_esc(f"{candidate.analysis_window_start_s:.1f}s + {candidate.analysis_window_seconds:.1f}s of {candidate.original_duration:.1f}s" if candidate.analysis_window_seconds else None)}</td></tr>
        </table>
        {components}
        {raw}
        {reason}
      </div>
    </article>"""


def _link(url: str | None) -> str:
    if not url:
        return "<span class='muted'>unknown</span>"
    safe = html.escape(url)
    if not url.startswith(("http://", "https://")):
        return safe
    return f"<a href='{safe}' rel='noopener nofollow'>{safe}</a>"


def render_html(report: RunReport) -> str:
    perf = report.performance
    counts = report.counts
    warnings = "".join(f"<li>{_esc(w)}</li>" for w in report.warnings)
    threshold_rows = "".join(
        f"<tr><th>{_esc(k)}</th><td>{_esc(v)}</td></tr>" for k, v in report.thresholds.items()
    )
    provider_rows = "".join(
        f"<tr><td>{_esc(s.provider)}</td><td>{_esc(s.status)}</td><td>{s.budget}</td>"
        f"<td>{s.queries_sent}</td><td>{s.raw_items}</td><td>{s.normalized_items}</td>"
        f"<td>{s.candidates_kept}</td><td>{s.elapsed_s:.2f}s</td>"
        f"<td>{_esc('; '.join(s.errors) if s.errors else None)}</td></tr>"
        for s in report.provider_stats
    )
    discovery_rows = (
        "".join(
            f"<tr><td>{_esc(method)}</td><td>{values.get('discovered', 0)}</td>"
            f"<td>{values.get('eligible', 0)}</td><td>{values.get('accepted', 0)}</td></tr>"
            for method, values in sorted(report.discovery_summary.items())
        )
        or "<tr><td colspan='4' class='muted'>none</td></tr>"
    )
    provenance_rows = (
        "".join(
            f"<tr><td>{_esc(status)}</td><td>{count}</td></tr>"
            for status, count in sorted(report.provenance_summary.items())
        )
        or "<tr><td colspan='2' class='muted'>not evaluated for this topic</td></tr>"
    )
    accepted = "".join(_candidate_card(c) for c in report.accepted) or "<p>No accepted media.</p>"
    uncertain = "".join(_candidate_card(c) for c in report.uncertain) or "<p>None.</p>"
    rejected = (
        "".join(
            _candidate_card(c, show_reason=True) for c in report.rejected[:MAX_REJECTED_IN_HTML]
        )
        or "<p>None.</p>"
    )
    rejected_note = (
        f"<p class='muted'>Showing {min(len(report.rejected), MAX_REJECTED_IN_HTML)} of "
        f"{len(report.rejected)} rejected candidates. Full list in rejected_media.json.</p>"
        if len(report.rejected) > MAX_REJECTED_IN_HTML
        else ""
    )
    insufficient = (
        "<div class='alert'>Insufficient media passed the mandatory gates for this topic. "
        "Gates were not lowered.</div>"
        if report.insufficient_media
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Phase 1 report - {_esc(report.topic)}</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         margin: 0; padding: 24px; line-height: 1.45; background: #fafafa; color: #16202a; }}
  h1 {{ font-size: 1.5rem; margin: 0 0 4px; }}
  h2 {{ font-size: 1.1rem; margin: 32px 0 12px; padding-bottom: 6px; border-bottom: 1px solid #d8dee6; }}
  .sub {{ color: #5b6773; margin: 0 0 16px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 10px; }}
  .kpi {{ background: #fff; border: 1px solid #e2e7ee; border-radius: 8px; padding: 10px 12px; }}
  .kpi b {{ display: block; font-size: 1.4rem; }}
  .kpi span {{ color: #5b6773; font-size: .8rem; text-transform: uppercase; letter-spacing: .04em; }}
  .card {{ display: flex; gap: 16px; background: #fff; border: 1px solid #e2e7ee; border-radius: 10px;
           padding: 14px; margin-bottom: 14px; }}
  .preview {{ flex: 0 0 260px; }}
  .preview img {{ width: 100%; border-radius: 6px; display: block; }}
  .noimg {{ width: 100%; height: 150px; display: flex; align-items: center; justify-content: center;
            background: #eef1f5; color: #7a8794; border-radius: 6px; font-size: .85rem; }}
  .frames {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; }}
  .frames img {{ width: 100%; border-radius: 4px; }}
  .frames figcaption {{ font-size: .7rem; color: #6b7784; text-align: center; }}
  .frames figure {{ margin: 0; }}
  .body {{ flex: 1; min-width: 0; }}
  .body h3 {{ margin: 0 0 8px; font-size: 1rem; overflow-wrap: anywhere; }}
  .meta {{ margin-bottom: 8px; }}
  .badge {{ display: inline-block; font-size: .72rem; padding: 2px 7px; border-radius: 99px;
            background: #eef1f5; color: #33414f; margin: 0 4px 4px 0; white-space: nowrap; }}
  .badge.ok {{ background: #e3f5e9; color: #14663a; }}
  .badge.warn {{ background: #fdf1dc; color: #7a4b06; }}
  .badge.bad {{ background: #fbe4e4; color: #8f1f1f; }}
  .badge.muted {{ background: #eef1f5; color: #6b7784; }}
  table.facts {{ border-collapse: collapse; font-size: .82rem; margin: 6px 0 10px; width: 100%; }}
  table.facts th {{ text-align: left; color: #5b6773; font-weight: 600; padding: 2px 10px 2px 0;
                    white-space: nowrap; vertical-align: top; }}
  table.facts td {{ overflow-wrap: anywhere; padding: 2px 0; }}
  table.facts a {{ color: #1d5fa8; }}
  .score {{ display: flex; align-items: center; gap: 8px; font-size: .78rem; margin: 3px 0; }}
  .score span {{ width: 130px; color: #445160; }}
  .score em {{ font-style: normal; width: 52px; text-align: right; color: #445160; }}
  .bar {{ flex: 1; height: 7px; background: #e9edf3; border-radius: 99px; overflow: hidden; }}
  .bar i {{ display: block; height: 100%; background: #2d7ff9; }}
  .raw, .muted {{ color: #6b7784; font-size: .76rem; }}
  .reason {{ margin-top: 8px; font-size: .82rem; background: #fdf3f3; border-left: 3px solid #d9534f;
             padding: 6px 10px; border-radius: 4px; }}
  table.providers {{ border-collapse: collapse; width: 100%; font-size: .8rem; background: #fff; }}
  table.providers td, table.providers th {{ border: 1px solid #e2e7ee; padding: 6px 8px; text-align: left; }}
  .kpis {{ margin: 12px 0 0; }}
  .kpis tr th {{ text-align: left; color: #5b6773; padding-right: 12px; }}
  .alert {{ background: #fdf1dc; border: 1px solid #f0d9a8; color: #6d4605; padding: 10px 12px;
            border-radius: 8px; margin: 12px 0; }}
  .rank {{ color: #2d7ff9; margin-right: 4px; }}
  @media (max-width: 720px) {{ .card {{ flex-direction: column; }} .preview {{ flex-basis: auto; }} }}
</style>
</head>
<body>
  <h1>Phase 1 media report</h1>
  <p class='sub'>
    Topic: <strong>{_esc(report.topic)}</strong>
    &middot; category: {_esc(report.category)}
    &middot; run: <code>{_esc(report.run_id)}</code>
    &middot; created {_esc(report.created_at.strftime("%Y-%m-%d %H:%M UTC"))}
  </p>
  {insufficient}
  <div class='grid'>
    <div class='kpi'><span>accepted</span><b>{counts.get("accepted", 0)}</b></div>
    <div class='kpi'><span>uncertain</span><b>{counts.get("uncertain", 0)}</b></div>
    <div class='kpi'><span>rejected</span><b>{counts.get("rejected", 0)}</b></div>
    <div class='kpi'><span>candidates</span><b>{counts.get("candidates", 0)}</b></div>
    <div class='kpi'><span>runtime</span><b>{f"{perf.total_seconds:.1f}s" if perf.total_seconds else "n/a"}</b></div>
    <div class='kpi'><span>peak RAM</span><b>{f"{perf.peak_rss_mb:.0f} MB" if perf.peak_rss_mb else "n/a"}</b></div>
  </div>

  <h2>Accepted media</h2>
  {accepted}

  <h2>Uncertain media (not accepted)</h2>
  {uncertain}

  <h2>Rejected media</h2>
  {rejected_note}
  {rejected}

  <h2>Provider health</h2>
  <table class='providers'>
    <tr><th>provider</th><th>status</th><th>budget</th><th>queries</th><th>raw</th>
        <th>normalized</th><th>used</th><th>time</th><th>errors</th></tr>
    {provider_rows}
  </table>

  <h2>Discovery method</h2>
  <table class='providers'>
    <tr><th>method</th><th>discovered</th><th>eligible</th><th>accepted</th></tr>
    {discovery_rows}
  </table>

  <h2>Provenance verification</h2>
  <table class='providers'><tr><th>status</th><th>candidates</th></tr>{provenance_rows}</table>

  <h2>Gates and thresholds</h2>
  <table class='providers'><tr><th>parameter</th><th>value</th></tr>{threshold_rows}</table>

  <h2>Performance</h2>
  <table class='providers'>
    <tr><th>metric</th><th>value</th></tr>
    <tr><th>total seconds</th><td>{_esc(perf.total_seconds)}</td></tr>
    <tr><th>search seconds</th><td>{_esc(perf.search_seconds)}</td></tr>
    <tr><th>download seconds</th><td>{_esc(perf.download_seconds)}</td></tr>
    <tr><th>model init seconds</th><td>{_esc(perf.model_init_seconds)}</td></tr>
    <tr><th>inference seconds</th><td>{_esc(perf.inference_seconds)}</td></tr>
    <tr><th>images analysed</th><td>{perf.images_analyzed}</td></tr>
    <tr><th>videos analysed</th><td>{perf.videos_analyzed}</td></tr>
    <tr><th>frames analysed</th><td>{perf.frames_analyzed}</td></tr>
    <tr><th>downloaded</th><td>{perf.download_bytes / (1024 * 1024):.1f} MB</td></tr>
    <tr><th>peak RSS</th><td>{_esc(perf.peak_rss_mb)} MB</td></tr>
    <tr><th>peak disk</th><td>{_esc(perf.peak_disk_mb)} MB</td></tr>
    <tr><th>model</th><td>{_esc(perf.model_id)} @ {_esc(perf.model_revision)}</td></tr>
  </table>

  <h2>Warnings</h2>
  <ul>{warnings or "<li class='muted'>none</li>"}</ul>
  <p class='muted'>
    Scores are normalized 0..1 heuristics. CLIP cosine similarity is shown raw and is not a
    calibrated probability. Accepted media still requires human review before publishing.
  </p>
</body>
</html>
"""


def summary_markdown(report: RunReport) -> str:
    """Compact job-summary fragment for GitHub Actions."""
    counts = report.counts
    lines = [
        f"## Phase 1 - {report.topic}",
        "",
        f"- run id: `{report.run_id}`",
        f"- accepted: **{counts.get('accepted', 0)}** "
        f"(uncertain {counts.get('uncertain', 0)}, rejected {counts.get('rejected', 0)})",
        f"- candidates evaluated: {counts.get('candidates', 0)}",
    ]
    if report.performance.total_seconds:
        lines.append(f"- runtime: {report.performance.total_seconds:.1f}s")
    if report.performance.peak_rss_mb:
        lines.append(f"- peak RSS: {report.performance.peak_rss_mb:.0f} MB")
    if report.insufficient_media:
        lines.append("- **insufficient media passed the mandatory gates**")
    lines += ["", "| provider | status | used | raw | time |", "| --- | --- | --- | --- | --- |"]
    for stat in report.provider_stats:
        lines.append(
            f"| {stat.provider} | {stat.status} | {stat.candidates_kept} | {stat.raw_items} "
            f"| {stat.elapsed_s:.1f}s |"
        )
    if report.accepted:
        lines += [
            "",
            "| rank | title | provider | final | subject |",
            "| --- | --- | --- | --- | --- |",
        ]
        for candidate in report.accepted[:10]:
            title = (candidate.title or candidate.media_url)[:60].replace("|", "\\|")
            lines.append(
                f"| {candidate.rank} | {title} | {candidate.provider} "
                f"| {candidate.final_score:.3f} | {candidate.subject_status.value} |"
            )
    if report.warnings:
        lines += ["", "### Warnings"] + [f"- {w}" for w in report.warnings]
    return "\n".join(lines) + "\n"
