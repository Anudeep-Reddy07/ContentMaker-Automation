"""Evidence enrichment, compact deterministic IDs and safe asset restoration."""

import hashlib
import json
import re
import shutil

from PIL import Image

from core.schemas import MediaType
from media.downloader import SafeDownloader
from media.validator import sniff_mime
from topics.config import load
from topics.evidence import EvidenceDraft, evidence_blocks, explicit_causal_support, materialize
from topics.links import article_body, excerpt_window
from topics.models import Claim, ClaimDraft, EvidenceReview, ResearchDraft, Source, Topic
from topics.package import PackageError, validate_package
from topics.research import (
    EVENT_GUIDANCE,
    Retriever,
    event_action,
    event_passages,
    review_passages,
    story_passages,
    verify,
)


def brief(package):
    return dict(
        **({"audience_version": 1} if package.get("audience_version") == 1 else {}),
        schema_version=1,
        topic=package["topic"],
        proposed_angle=package["narrative_angle"],
        claims={f"C{i + 1}": c for i, c in enumerate(package["verified_claims"])},
        excluded_claims=package.get("excluded_claims", []),
        sources=package["sources"],
        media={f"M{i + 1}": a for i, a in enumerate(package["accepted_media"])},
    )


def omitted_actions(report):
    """Recover proposals from single-source event passages, never their old verdict."""
    if not report.is_file():
        return []
    proposals = []
    for raw in json.loads(report.read_text()).get("rejected", []):
        claim = Claim.model_validate(raw)
        if (
            claim.verification_status == "Partially supported"
            and claim.risk == "quantitative"
            and (action := event_action(claim))
        ):
            proposals.append(action.model_dump())
    return proposals


def complete_passages(package, archive):
    """Give the final reviewer the exact supporting sentence for a split modifier.

    Only use the same paragraph or a passage already cited for this subject in
    that document. This never adds a proposition or another independent source.
    """
    if not archive.is_file():
        return
    documents = {
        s["url"]: article_body(s["text"])
        for r in json.loads(archive.read_text())
        if r["topic_id"] == package["topic"]["topic_id"]
        for s in r["sources"]
        if s.get("text") and s.get("credible")
    }
    claims = package["verified_claims"]
    cited = [e.copy() for c in claims for e in c["supporting"]]
    for claim in claims:
        if len(claim["supporting"]) != 1:
            continue
        entry = claim["supporting"][0]
        text = documents.get(entry["url"], "")
        quote = entry["excerpt"]
        if not text or text.count(quote) != 1:
            continue
        missing = set(re.findall(r"\b([a-z]{5,})(?=-| season\b| cycle\b)", claim["text"].lower()))
        missing = {term for term in missing if term not in quote.lower()}
        if not missing:
            continue
        following = text.partition(quote)[2].split("\n", 1)[0]
        end = re.match(r" +[^.!?]{16,350}[.!?](?:\[\d+\])*", following)
        if end and len(quote + end[0]) <= 1200 and any(t in end[0].lower() for t in missing):
            entry["excerpt"] = quote + end[0]
        elif other := next(
            (
                e
                for e in cited
                if e["url"] == entry["url"]
                and e["excerpt"] in text
                and any(t in e["excerpt"].lower() for t in missing)
            ),
            None,
        ):
            claim["supporting"].append(other.copy())


def compact(content):
    return dict(
        subject=content["topic"]["primary_subject"],
        category=content["topic"]["category"],
        proposed_angle=content["proposed_angle"],
        claims={
            k: dict(
                text=c["text"],
                risk=c["risk"],
                evidence=c["supporting"],
                uncertainty=c.get("contradictory", []),
            )
            for k, c in content["claims"].items()
        },
        media={
            k: {
                f: a.get(f)
                for f in [
                    "title",
                    "description",
                    "width",
                    "height",
                    "duration",
                    "media_type",
                    "context_only",
                ]
            }
            for k, a in content["media"].items()
        },
        media_policy="All assets are contextual unless their specific fact depiction was independently verified. Preserve full images and comparison labels; do not imply footage of a mechanism.",
    )


def scope_problem(subject, text, claims):
    """Do not transfer a qualified characteristic to a named subject by proximity."""
    name = subject.casefold()
    if not re.search(rf"\b{re.escape(name)}s?\b", text.casefold()):
        return False
    for claim in claims:
        for e in claim["supporting"]:
            passage = e["excerpt"].casefold()
            if name in passage or not re.search(
                r"\b(often|sometimes|typically|usually|may|can)\b", passage
            ):
                continue
            terms = re.findall(r"\b[a-z]+[-‑][a-z]+\b", passage)
            if any(
                t in text.casefold()
                and not any(
                    name in c["excerpt"].casefold() and t in c["excerpt"].casefold()
                    for item in claims
                    for c in item["supporting"]
                )
                for t in terms
            ):
                return True
    return False


def stronger_than_evidence(claim):
    evidence = " ".join(e["excerpt"] for e in claim["supporting"]).lower()
    statement = claim["text"].lower()
    if inferred_as_fact(statement, evidence):
        return True
    if "significantly" in statement and "significan" not in evidence:
        return True
    if (
        re.search(
            r"\b(?:could|may|might) (?:contribute|help|support|assist|be helpful)\b", evidence
        )
        and re.search(
            r"\b(?:provides?|causes?|ensures?|necessary|allows?|enables?|provided by)\b", statement
        )
        and not re.search(r"\b(?:could|may|might|potentially|possibly)\b", statement)
        and not any(statement in e["excerpt"].lower() for e in claim["supporting"])
    ):
        return True
    # An observed difference in one experiment is distinct from the
    # researchers' proposed explanation or a general limit on performance.
    if (
        re.search(r"\b(?:could|may|might) be (?:limited|constrained|reduced|explained)\b", evidence)
        and re.search(r"\b(?:limited|constrained|reduced|explained)\b", statement)
        and not re.search(r"\b(?:could|may|might|possibly|potentially|suggests?)\b", statement)
    ):
        return True
    return bool(
        re.search(r"\bresistan(?:t|ce)\b", evidence)
        and re.search(r"\b(prevents?|unbreakable|immune)\b", claim["text"].lower())
        and not re.search(r"\b(prevents?|unbreakable|immune)\b", evidence)
    )


def inferred_as_fact(statement, evidence):
    """Detect concrete flips from reduced access to exclusion and hypothesis to event."""
    exclusion = r"\b(?:barred|barring|blocked|prevent(?:s|ed)?|kept out|inaccessible|shut out|too \S+ to support)\b"
    if (
        re.search(exclusion, statement)
        and re.search(
            r"\b(?:access|water[s]?|habitat|coast\w*|reach\w*|enter\w*|region|entry|passage|route)\b",
            statement,
        )
        and not re.search(
            exclusion + r"|\b(?:impeded|obstructed|could not|unable to|impossible)\b", evidence
        )
    ):
        return True
    return bool(
        re.search(
            r"\b(?:appears? to (?:have|be)|may have|could have|might have|possibly|hypothesiz\w+)\b",
            evidence,
        )
        and re.search(
            r"\b(?:follow(?:s|ed)?|lead[s]? to|led to|caus(?:es|ed)|chase[d]?|attract(?:s|ed)?|drove|drives?|prompted|triggered|explains?)\b",
            statement,
        )
        and not re.search(
            r"\b(?:appear\w*|seem\w*|may|might|possibly|could|suggest\w*|likely|hypothes\w*|think|suspect\w*)\b",
            statement,
        )
        and statement not in evidence
    )


def suggested_omissions(claims, decisions):
    """Only propose a single unsupported modifier deletion. Never grant support here."""
    edits = {}
    for decision in decisions:
        key = decision["assertion_id"]
        if key not in claims or decision["supported"]:
            continue
        claim = claims[key]
        correction = decision.get("corrected_wording")
        if not correction or claim["risk"] != "ordinary" or claim.get("contradictory"):
            return {}
        words = claim["text"].split()
        evidence = " ".join(e["excerpt"] for e in claim["supporting"]).lower()
        for i, word in enumerate(words):
            if (
                word
                in {
                    "incorrectly",
                    "wrongly",
                    "mistakenly",
                    "surprisingly",
                    "dramatically",
                    "rapidly",
                    "significantly",
                    "remarkably",
                    "deliberately",
                    "clearly",
                    "strongly",
                }
                and word not in evidence
                and word in decision["reason"].lower()
                and words[:i] + words[i + 1 :] == correction.split()
            ):
                edits[key] = correction
                break
        else:
            return {}
    return edits


def retained_findings(revision, revised, archive):
    """Changing an overstatement must not delete an independent supported outcome."""
    if not revision.get("replace_claims") or not archive.is_file():
        return []
    previous = revision["script"]
    documents = {
        s["url"]: article_body(s["text"])
        for record in json.loads(archive.read_text())
        if record["topic_id"] == previous["topic_id"]
        for s in record["sources"]
        if s.get("credible")
    }
    seen = {e["excerpt"] for c in revised for e in c["supporting"]}
    result = []
    for key, claim in previous["brief"]["claims"].items():
        if (
            key in revision["replace_claims"]
            or not claim["central"]
            or claim["verification_status"] != "Supported"
            or claim["risk"] != "ordinary"
            or claim.get("contradictory")
            or stronger_than_evidence(claim)
        ):
            continue
        if claim["supporting"] and all(
            e["excerpt"] not in seen and e["excerpt"] in documents.get(e["url"], "")
            for e in claim["supporting"]
        ):
            result.append(claim)
            seen.update(e["excerpt"] for e in claim["supporting"])
    return result


def bibliography_only(package, path):
    """A paper title listed in a bibliography is not the underlying paper."""
    if not path.is_file():
        return False
    records = json.loads(path.read_text())
    texts = {
        s["url"]: s["text"]
        for record in records
        if record["topic_id"] == package["topic"]["topic_id"]
        for s in record["sources"]
        if s.get("text")
    }

    return any(
        e["excerpt"] in texts.get(e["url"], "")
        and e["excerpt"] not in article_body(texts[e["url"]])
        for c in package["verified_claims"]
        for e in c["supporting"]
    )


def source_context(package, path):
    """Identify a source's population without inferring that all its readers share a trait."""
    documents = {}
    if path.is_file():
        documents = {
            s["url"]: article_body(s["text"])
            for r in json.loads(path.read_text())
            if r["topic_id"] == package["topic"]["topic_id"]
            for s in r["sources"]
            if s.get("text") and s.get("credible")
        }
    titles = {s["url"]: s["title"] for s in package["sources"]}
    context = {}
    for i, claim in enumerate(package["verified_claims"], 1):
        sources = []
        for citation in claim["supporting"]:
            url = citation["url"]
            document = documents.get(url, "")
            if document and citation["excerpt"] not in document:
                raise PackageError("approved excerpt absent from archived article body")
            entry = {"url": url, "title": titles[url]}
            # Keep only the first actual alias, never the remainder of the introduction.
            alias = re.match(
                r"^[^,\n]{3,80}, (?:commonly |also )?known as [^,.\n]{3,80}(?=,|\.)", document, re.I
            )
            if alias and alias[0].casefold().startswith(titles[url].casefold() + ","):
                entry["identity_excerpt"] = alias[0]
            sources.append(entry)
        context[f"C{i}"] = sources
    return context


async def literal_repair(package, current, path, llm):
    """Repair an over-interpreted paraphrase from its original article sentences."""
    records = json.loads(path.read_text())
    sources = {
        s["url"]: Source.model_validate(s)
        for r in records
        if r["topic_id"] == package["topic"]["topic_id"]
        for s in r["sources"]
        if s.get("credible")
    }
    claims = []
    anchors = current + package["verified_claims"]
    for c in anchors:
        if c["risk"] != "ordinary" or c.get("contradictory"):
            continue
        for e in c["supporting"]:
            source = sources.get(e["url"])
            if not source:
                continue
            sentences = list(
                evidence_blocks(
                    [dict(url=source.url, text=excerpt_window(source.text, None, len(source.text)))]
                ).values()
            )
            for i, item in enumerate(sentences):
                if item.excerpt != e["excerpt"]:
                    continue
                candidates = [item]
                if i and re.match(
                    r"(?i)(?:when |if )?(?:these|those|they|it|this)\b", item.excerpt
                ):
                    candidates.insert(0, sentences[i - 1])
                for passage in candidates:
                    text = re.sub(r"\[\d+\]", "", passage.excerpt).strip()
                    if (
                        len(text) <= 300
                        and not text.startswith(("-", "↑"))
                        and not any(x.text == text for x in claims)
                    ):
                        claims.append(
                            ClaimDraft(
                                text=text, central=True, risk="ordinary", supporting=[passage]
                            )
                        )
                break
    if not claims:
        raise PackageError("No matching archived sentences")
    draft = ResearchDraft(claims=claims[:4])
    pairs = [
        dict(id=f"{i}:s:0", claim=c.text, excerpt=c.supporting[0].excerpt)
        for i, c in enumerate(draft.claims)
    ]
    review = await llm.ask(
        "Check direct entailment. Return supported_pairs and contradicted_pairs by exact ID. Reject titles, fragments and unsupported inferences.",
        dict(pairs=pairs),
        EvidenceReview,
    )
    verified = verify(draft, list(sources.values()), review, "adaptive")
    accepted = [
        c.model_dump()
        for c in verified
        if c.verification_status == "Supported" and explicit_causal_support(c)
    ]
    if not accepted:
        raise PackageError("No verified article sentences")
    return dict(verified_claims=accepted, narrative_angle=accepted[0]["text"])


async def enrich(package, research_path, llm, *, expand=False):
    """One extraction and one independent verification, using existing documents only."""
    if (
        not expand
        and len({e["excerpt"] for c in package["verified_claims"] for e in c["supporting"]}) >= 3
        and len(package["verified_claims"]) >= 3
    ) or not research_path.exists():
        return package, dict(
            attempted=False, reason="sufficient claims or no archived source bodies"
        )
    records = json.loads(research_path.read_text())
    records = [r for r in records if r["topic_id"] == package["topic"]["topic_id"]]
    sources = [Source.model_validate(s) for r in records for s in r["sources"] if s.get("credible")]
    if not sources:
        return package, dict(attempted=False, reason="no reliable archived documents")
    topic = Topic.model_validate(package["topic"])
    documents = []
    for s in sources[:2]:
        text = excerpt_window(s.text, topic, limit=3500)
        if expand:
            # An anaphoric quote such as "the contrast suggests" needs the preceding
            # observations. Include them as candidates, never as preapproved facts.
            body = article_body(s.text)
            offsets = [
                body.find(e["excerpt"])
                for c in package["verified_claims"]
                for e in c["supporting"]
                if e["url"] == s.url and e["excerpt"] in body
            ]
            if offsets:
                offset = min(offsets)
                start = max(0, offset - 3300)
                if start:
                    start = body.rfind("\n", 0, start) + 1
                end = min(len(body), offset + 700)
                if end < len(body) and body.rfind("\n", offset, end) > offset:
                    end = body.rfind("\n", offset, end)
                text = body[start:end][:4100]
        documents.append(dict(url=s.url, text=text))
    blocks = evidence_blocks(documents, paragraphs=expand)
    rebuilding = not package["verified_claims"] and bool(package.get("story_profile"))
    development = (expand or rebuilding) and package.get("story_profile", {}).get("format")
    if development == "chronology" and not rebuilding:
        # Previous extraction merged the events with uncorroborated figures.
        # Reopen only the archived excerpts and require fresh entailment.
        claims = [Claim.model_validate(c) for r in records for c in r.get("claims", [])]
        blocks = event_passages(claims, sources) or blocks
    elif development:
        used = {e["excerpt"] for c in package["verified_claims"] for e in c["supporting"]}
        blocks = story_passages(sources, topic, used) or blocks
    if not blocks:
        return package, dict(attempted=False, reason="no eligible article passages")
    guidance = ""
    if len(sources) == 1 and not (sources[0].primary_document and sources[0].reliability_tier == 1):
        guidance = (
            "Only one secondary source is available. Choose qualitative observations and methods. "
            "Do not choose estimates, dates, numbers, records, rankings, forecasts, or disputed "
            "hypotheses. Do not drop a limiting condition to make a claim qualify. "
            "What did people examine? What did they notice? How did they reason from it? "
            "Extract concrete clues from the body of the report, not the headlines. "
        )
    if development == "chronology":
        guidance += EVENT_GUIDANCE + (
            "Fill the missing turning points between the approved facts. Include the specific setback, how the people coped, "
            "and the journey or action that changed the situation. Each new step should stand on its own. "
        )
    elif development == "behavior":
        guidance += (
            "Find concrete details of how the behavior starts and how it ends. Look for interactions, obstacles, adaptations and the circumstances of a return. "
            "Distinguish males, females, adults and young where relevant. No guesses about what happens after the account ends. "
        )
    elif any("participants" in d["text"].casefold() for d in documents):
        guidance += (
            "For an experiment tell the story through the design. Extract distinct qualitative steps: "
            "the task, what participants were told or believed, what was held constant and which "
            "condition produced the reported outcome. Include a direct observation for each, "
            "not a repeated finding, significance claim, proposed explanation or universal rule. "
            "Omit model version numbers and incidental names. Distinguish what people thought "
            "from what actually happened. Use plain English. "
        )
        blocks = {
            k: v for k, v in blocks.items() if v.excerpt.rstrip().endswith((".", "!", '"', "”"))
        }
        if not blocks:
            return package, dict(attempted=False, reason="no complete reported observations")
    if rebuilding:
        guidance += (
            "Reconstruct a complete evidence set from the archived passages. Aim for six to eight "
            "connected observations. Use the main text, not teasers. Distinguish a change in frequency "
            "from an absolute barrier. Preserve what was observed, what might explain it and what "
            "remains uncertain. Keep common names with their subjects and explain unfamiliar terms. "
        )
    if expand and development and len(sources) == 1 and not sources[0].primary_document:
        guidance += (
            "The earlier brief already has the headline result. Focus on how people know it. "
            "Which particular things were observed, compared or tracked? What did one concrete observation show? "
            "Is there a consequence that changes how we see the opening? Keep context and local limits. "
            "Omit incidental figures and coordinates. Preserve conditional language. No new causes. "
            "Separate observations from hypotheses into different claims. "
        )
    draft = materialize(
        await llm.ask(
            guidance
            + ("" if rebuilding else "Find up to four missing clues for the spoken story. ")
            + "Extract concrete observations, especially contrasting outcomes or a surprising discovery. Prefer the setting and observations behind a contrast over restating the conclusion. Each new claim must follow from ONE excerpt alone including names. Preserve may, scope, material properties and species. Resistance is not prevention. Do not extend general findings to an example. No bibliographic entries, invented details, unnecessary dates, measurements or records. Classify risk honestly. Use only E-number evidence IDs.",
            dict(
                question=topic.narrative_angle,
                approved=[c["text"] for c in package["verified_claims"]],
                evidence={k: v.excerpt for k, v in blocks.items()},
            ),
            EvidenceDraft,
        ),
        blocks,
    )
    from storytelling.development import lost_scope

    if development == "chronology" and len(sources) == 1 and not sources[0].primary_document:
        draft.claims = [event_action(c) or c for c in draft.claims]
    claims, review = await review_passages(llm, draft, sources, "adaptive")
    for i, claim in enumerate(claims):
        if claim.verification_status == "Supported" and (
            draft.claims[i].contradictory
            or any(k.startswith(f"{i}:") for k in review.contradicted_pairs)
            or (development and lost_scope(claim.text, [c.excerpt for c in claim.supporting]))
        ):
            claim.verification_status = "Unverified"
            claim.policy_explanation = "unresolved conflict or qualifier"
    existing = {c["claim_id"] for c in package["verified_claims"]}
    added = [
        c.model_dump()
        for c in claims
        if c.verification_status == "Supported"
        and c.claim_id not in existing
        and not stronger_than_evidence(c.model_dump())
    ]
    if not package["verified_claims"] and added:
        central = [c for c in added if c["central"]] or added[:1]
        for c in central:
            c["central"] = True
        package["narrative_angle"] = central[0]["text"]
        for asset in package["accepted_media"]:
            asset["claim_mapping"] = [
                dict(
                    claim_id=c["claim_id"],
                    relation="subject_context",
                    verified_fact_depiction=False,
                )
                for c in central
            ]
    package["verified_claims"].extend(added)
    return package, dict(
        attempted=True,
        added=added,
        rejected=[c.model_dump() for c in claims if c.verification_status != "Supported"],
    )


async def restore_media(package, root, output, core, client):
    """Reuse accepted files, or recover their exact bytes. Never silently replace changed content."""
    directory = output / "media"
    directory.mkdir(exist_ok=True)
    downloader = SafeDownloader(core.settings, client=client, temp_dir=directory)
    access = Retriever(client, load(), core.settings)
    assets, errors, requests = [], [], 0
    for asset in package["accepted_media"]:
        try:
            candidate = root / asset.get("artifact_path", "missing")
            if not candidate.resolve().is_relative_to(root.resolve()):
                raise PackageError("asset path escapes package root")
            if not candidate.is_file():
                requests += 1
                await access.permitted(asset["media_url"])
                result = await downloader.download(
                    asset["media_url"], media_type=MediaType(asset["media_type"])
                )
                candidate = result.path
            if candidate.stat().st_size > (50 if asset["media_type"] == "video" else 15) * 1024**2:
                raise PackageError("asset exceeds size cap")
            if hashlib.sha256(candidate.read_bytes()).hexdigest() != asset["content_sha256"]:
                raise PackageError("checksum mismatch")
            mime = sniff_mime(candidate.read_bytes()[:8192])
            if not mime or not mime.startswith(asset["media_type"] + "/"):
                raise PackageError("media type mismatch")
            target = directory / (asset["candidate_id"] + candidate.suffix)
            if candidate.resolve() != target.resolve():
                shutil.copyfile(candidate, target)
            item = dict(asset, artifact_path=str(target.relative_to(output)))
            if item["media_type"] == "image":
                with Image.open(target) as image:
                    item["width"], item["height"] = image.size
                    image.verify()
            assets.append(item)
        except Exception as exc:
            errors.append(dict(asset=asset["candidate_id"], reason=str(exc)))
    package["accepted_media"] = assets
    try:
        validate_package(package)
    except PackageError as exc:
        raise PackageError(str(exc) + "; asset failures: " + json.dumps(errors)) from exc
    return package, dict(recovery_requests=requests, errors=errors)
