"""Long-form Short writing instructions and small, claim-bound edits."""

import re
from collections import Counter
from itertools import pairwise

from pydantic import Field

from storytelling.grounding import display_numbers, numerical_gap, quantities
from storytelling.models import Draft, Hook, Model, Segment
from storytelling.timing import speech_seconds
from topics.evidence import evidence_blocks
from topics.links import terms
from topics.package import PackageError

TENTATIVE = re.compile(
    r"\b(?:may|might|could|possibly|perhaps|likely|apparently|probably|thought to|is thought|believ\w*|suggest\w*|suspect\w*|theor\w*|hypothes\w*|seems?|appear(?:s|ed)? to)\b",
    re.I,
)
OCCURRENCE = re.compile(
    r"\b(?:often|typically|usually|frequently|sometimes|most|many|some|can|may|could|generally|commonly|tend to)\b",
    re.I,
)


def lost_scope(statement, passages):
    """Check the matching proposition, not every qualifier in a multi-sentence quote."""
    if not statement or statement.endswith("?"):
        return None

    def stems(text):
        return {
            word[:6]
            for word in re.findall("[a-z]{4,}", text.lower())
            if word
            not in {
                "their",
                "they",
                "from",
                "that",
                "this",
                "which",
                "were",
                "there",
                "them",
                "have",
                "with",
                "when",
                "into",
            }
        }

    words = stems(statement)
    candidates = [
        (len(words & stems(s)), s)
        for quote in passages
        for s in re.split(r"(?<=[.!?])(?:\[\d+\])*\s+", quote)
    ]
    if not candidates:
        return None
    matched, phrase = max(candidates, key=lambda pair: pair[0])
    if matched < 2 and not any(len(w) >= 6 for w in words & stems(phrase)):
        return None
    if TENTATIVE.search(phrase) and not TENTATIVE.search(statement):
        return "Keep a proposed explanation tentative. Use may, might or likely, in plain spoken English."
    if OCCURRENCE.search(phrase) and not (
        OCCURRENCE.search(statement) or TENTATIVE.search(statement)
    ):
        if re.search(
            r"\b(?:survivors|those (?:who|that)|can|if|not all|for instance|for example)\b",
            statement,
            re.I,
        ):
            return None
        return "Preserve the source's limits on who, how often and what can happen. Do not imply that it always happens."
    return None


def distinct_observation(line, claim):
    """Resolve scope inside a mixed claim using its independently cited sentences.

    A report can establish that X moved, and separately hypothesize that Y
    followed X. Require the concrete observation in its own affirmative
    sentence and reject any leakage of words specific to the hypothesis.
    The independent reviewer still sees both propositions and the full source.
    """
    if not TENTATIVE.search(claim["text"]):
        return False
    pieces = [
        sentence
        for quote in claim.get("supporting", [])
        for sentence in re.split(r"(?<=[.?!])\s+", quote["excerpt"])
    ]
    if not any(TENTATIVE.search(p) for p in pieces):
        return False

    def terms(s):
        return {
            t[:6]
            for t in re.findall("[a-z]{3,}", s.lower())
            if t
            not in {
                "for",
                "the",
                "its",
                "their",
                "from",
                "that",
                "this",
                "into",
                "was",
                "are",
                "has",
                "have",
                "had",
                "were",
                "these",
                "they",
                "and",
                "with",
                "then",
            }
        }

    words = terms(line)
    hypothesis = set().union(*(terms(p) for p in pieces if TENTATIVE.search(p)))
    for p in pieces:
        observed = terms(p)
        if (
            TENTATIVE.search(p)
            or OCCURRENCE.search(p)
            or re.search(r"\b(?:not|never|no|only|unless|except|without|if|but|rarely)\b", p, re.I)
        ):
            continue
        if (
            len(words & observed) >= 4
            and not words & (hypothesis - observed)
            and words <= observed | terms(claim["text"])
            and len(words - observed) <= 2
        ):
            return True
    return False


def qualification_edits(draft, claims):
    """Protect the scope of a spoken claim even when its ID was cited correctly."""
    issues = {}
    for s in draft.segments:
        if not s.factual or not set(s.claim_ids) <= claims.keys():
            continue
        gap = lost_scope(s.text, [claims[k]["text"] for k in s.claim_ids])
        if gap and not (
            gap.startswith("Keep a proposed")
            and len(s.claim_ids) == 1
            and distinct_observation(s.text, claims[s.claim_ids[0]])
        ):
            issues[s.segment_id] = gap
        if (
            re.search(r"\b(?:die[sd]?|dying|deaths?|perish\w*|dead|killed)\b", s.text, re.I)
            and any(
                re.search(
                    r"\b(?:often|usually|some|many|can|may|sometimes)\b.{0,55}\b(?:die[sd]?|dying|deaths?|perish\w*|dead|killed)\b",
                    claims[k]["text"],
                    re.I,
                )
                for k in s.claim_ids
            )
            and not (OCCURRENCE.search(s.text) or TENTATIVE.search(s.text))
        ):
            issues[s.segment_id] = (
                "Make clear this outcome is not universal. Do not infer how soon it happens."
            )
    return issues


def claim_qualifiers(claims):
    """Return specific source mismatches for an evidence-bound correction."""
    return {
        k: problem
        for k, c in claims.items()
        if c["risk"] == "ordinary"
        and not c.get("contradictory")
        and (problem := lost_scope(c["text"], [e["excerpt"] for e in c["supporting"]]))
    }


def pending_edits(draft, claims):
    """Reopen only demonstrable qualifier changes in an unpublished review."""
    issues = qualification_edits(draft, claims)
    facts = claim_qualifiers(claims)
    if not issues and not facts:
        return {}, {}
    # A single qualified proposition may straddle a cut. Review the connected
    # subject and outcome together. Preserve all unrelated narration verbatim.
    affected = {k for s in draft.segments if s.segment_id in issues for k in s.claim_ids}
    for s in draft.segments:
        for k in s.claim_ids:
            if (
                (k in facts or k in affected)
                and (
                    len(s.text.split()) > 6
                    or s == draft.segments[0]
                    or TENTATIVE.search(claims[k]["text"])
                )
                and not re.search(r"\b(?:survivors|those who)\b", s.text, re.I)
            ):
                issues.setdefault(
                    s.segment_id,
                    facts.get(
                        k, "Keep the original caveat on the affected action across these lines."
                    ),
                )
    issues["angle"] = "Use a question, avoiding any absolute promise about the outcome."
    # Do not let a dependent closing sentence reverse a qualification restored
    # just before the payoff. Ask for one concrete supported consequence.
    if any(s.segment_id in issues for s in draft.segments[-3:]):
        for s in draft.segments[-2:]:
            if s.factual:
                issues.setdefault(
                    s.segment_id,
                    "Resolve the opening through a concrete effect in the passage. Avoid implied timing, direct causation or details about unseen individuals.",
                )
                for k in s.claim_ids:
                    if claims[k]["risk"] == "ordinary" and not claims[k].get("contradictory"):
                        facts.setdefault(
                            k,
                            "Specify the actual consequence in context. Keep its timing and beneficiaries faithful to the passage.",
                        )
    return issues, facts


def prepare_numbers(draft):
    """Use one caption token for multiword integers before checking the draft."""
    for row in [*draft.hooks, *draft.segments]:
        row.text = display_numbers(row.text)
    return draft


def evidence_edits(draft, claims):
    """Revisit unsafe precision before paying for a full narrative review."""
    facts = {
        key: gap
        for key, c in claims.items()
        if not c.get("contradictory") and (gap := numerical_gap(c))
    }
    if not facts:
        return {}, {}
    # In the same review, check attribution when the grantee and the actor
    # have been stitched together from different paragraphs.
    for key, c in claims.items():
        if key not in facts and len(c["supporting"]) > 1 and c["risk"] == "ordinary":
            facts[key] = (
                "Describe just the action in one passage. Keep the actors distinct from the recipients and use plain language instead of acronyms."
            )
    for key, c in claims.items():
        if (
            key not in facts
            and c["risk"] == "ordinary"
            and re.search(r"\b[A-Z]{3,}\b", c["text"])
            and any(
                not any(name in e["excerpt"] for e in c["supporting"])
                for name in re.findall(r"\b[A-Z]{3,}\b", c["text"])
            )
        ):
            facts[key] = (
                "Drop acronyms and unverified affiliations. Keep the specific observed activity."
            )
    lines = {
        s.segment_id: "Use only the corrected C entries. Emphasize the human stakes, the specific action or the physical effect. Keep the timeline clear. No invented detail or motive."
        for s in draft.segments
        if facts.keys() & set(s.claim_ids)
    }
    lines["angle"] = "Ask about the turning point without presuming a result."
    for hook in draft.hooks:
        if set(hook.claim_ids) & facts.keys():
            lines[hook.hook_id] = (
                "Open with a concrete question about the situation in the cited facts."
            )
    return lines, facts


def single_passage(claim):
    """Recover from composites using an exact sentence, subject to fresh verification."""
    if claim.get("contradictory") or len({e["url"] for e in claim["supporting"]}) != 1:
        return None
    words = terms(claim["text"])
    numbers = quantities(claim["text"])
    candidates = []
    for quote in claim["supporting"]:
        pieces = evidence_blocks([dict(url=quote["url"], text=quote["excerpt"])])
        for sentence in pieces.values():
            text = sentence.excerpt
            if (
                len(text) > 600
                or text not in quote["excerpt"]
                or numerical_gap(dict(text=text, supporting=[sentence.model_dump()]))
            ):
                continue
            overlap = len(words & terms(text))
            if overlap < 2:
                continue
            score = (len(numbers & quantities(text)), overlap / len(terms(text)) ** 0.5)
            candidates.append((score, sentence.model_dump()))
    if candidates:
        return max(candidates, key=lambda pair: pair[0])[1]
    return None


def source_spill(draft, claims):
    """Flag concrete details copied from a broad quote beyond the approved fact."""
    issues = {}
    for s in draft.segments:
        if not s.factual or not set(s.claim_ids) <= claims.keys():
            continue
        sources = [claims[k] for k in s.claim_ids]
        extra = terms(s.text) - terms(" ".join(c["text"] for c in sources))
        passage = " ".join(e["excerpt"] for c in sources for e in c.get("supporting", []))
        added = {term for term in extra & terms(passage) if len(term) >= 7}
        if len(added) >= 2:
            issues[s.segment_id] = (
                "Keep only the consequence or action explicitly in your cited facts. "
                "Do not introduce other individuals or places from the broader passage: "
                + ", ".join(sorted(added))
            )
    return issues


def unsupported_limits(text, facts):
    """Flag invented states of mind, exclusivity, lost ability or time limits."""
    for pattern, support, issue in (
        (
            r"\b(?:immediately|instantly|right (?:after|away)|as soon as)\b",
            r"\b(?:immediat\w*|instant\w*|right (?:after|away)|as soon as|at once)\b",
            "Preserve sequence without implying how much time passed.",
        ),
        (
            r"\b(?:trigger\w*|caus\w*|force[sd]?)\b",
            r"\b(?:trigger\w*|caus\w*|forc\w*|leads? to|makes? them|induces?|prompts?|results? in)\b",
            "Report the timing or observation without adding a cause.",
        ),
        (
            r"\b(?:(?:brimming|filled) with (?:hope|fear|confidence)|panic(?:ked)?|realiz(?:ing|ed) (?:that |the |they ))\b",
            r"\b(?:hop\w*|fear\w*|confiden\w*|panic\w*|reali[sz]\w*)\b",
            "Describe the recorded action without inventing what participants thought or felt.",
        ),
        (
            r"\b(?:their|our|its|his|her|the) (?:one and )?only \w+",
            r"\b(?:only|sole|single|last remaining|one and only)\b",
            "Remove the unsupported claim of exclusivity. Identify the specific subject.",
        ),
        (
            r"\b(?:los(?:e|es|t|ing) (?:their |the |its )?ability to|no longer (?:can|able)|can no longer)\b",
            r"\b(?:unable|cannot|can't|no longer|los(?:e|es|t|ing) (?:their |the |its )?ability|incapable)\b",
            "Describe the documented change without implying a total loss of ability.",
        ),
        (
            r"\b(?:until|till|through) (?:the )?(?:next|following|entire|whole)\b",
            r"\b(?:until|till|through|throughout|entire|whole|all year)\b",
            "Remove the invented interval. End at the last explicitly supported event.",
        ),
    ):
        if re.search(pattern, text, re.I) and not re.search(support, facts, re.I):
            return issue
    return None


def exhausted_payoff(draft, claims):
    """An unsupported assertion plus three cuts on the same closing fact warrants a recut."""
    last = draft.segments[-3:]
    if (
        len(last) != 3
        or len(last[0].claim_ids) != 1
        or not all(s.claim_ids == last[0].claim_ids for s in last)
    ):
        return False
    return any(
        unsupported_limits(s.text, " ".join(claims[k]["text"] for k in s.claim_ids))
        for s in draft.segments
        if s.claim_ids
    )


def clipped_modifiers(draft, claims):
    """Catch a rate of change shortened into a property of the subject."""
    issues = {}
    for line in draft.segments:
        if not set(line.claim_ids) <= claims.keys():
            continue
        linked = [claims[k] for k in line.claim_ids]
        facts = " ".join(c["text"] for c in linked).casefold()
        quotes = " ".join(e["excerpt"] for c in linked for e in c.get("supporting", [])).casefold()
        for term in re.finditer(r"\b(fast|slow|quick|rapid)[‑-]([a-z]+ing)\b", quotes):
            prefix = term[1]
            # e.g. fast-growing cells need not be fast cells. If another
            # passage actually describes their speed, leave it to review.
            bare = re.search(rf"\b{prefix} (?:[a-z]+ )?([a-z]+s)\b", line.text.casefold())
            if (
                bare
                and re.search(rf"\b{bare[1]}\b", facts)
                and bare[0] not in quotes
                and bare[0] not in facts
            ):
                issues[line.segment_id] = (
                    f"The source says {term[0]}. The rate refers to {term[2]}, "
                    f"not to the speed or type of {bare[1]}. Remove the bare adjective. "
                    "Describe what changes in everyday language. Contrast capabilities "
                    "without implying a loss, total conversion or change of size."
                )
    return issues


def relation_edits(draft, claims):
    """A real object and a real action in different facts need not form a true pair."""
    issues = source_spill(draft, claims)
    issues.update(clipped_modifiers(draft, claims))
    for s in draft.segments:
        # A model can mark a declarative closing line as a transition.
        # Check the words even when the generated factual flag is false.
        if not set(s.claim_ids) <= claims.keys():
            continue
        lines = [claims[k]["text"].lower() for k in s.claim_ids]
        facts = " ".join(lines)
        text = s.text.lower()
        if problem := unsupported_limits(text, facts):
            issues[s.segment_id] = problem
        for direction, opposite in (
            ("inland", "sea|coast|ocean|shore"),
            ("offshore|seaward", "inland|interior"),
        ):
            if (
                re.search(
                    rf"\b(?:head|move|travel|march|walk|go|migrate)\w* (?:{direction})\b", text
                )
                and re.search(
                    rf"\b(?:to|toward|towards|for) (?:the )?(?:\w+ ){{0,2}}(?:{opposite})\b", facts
                )
                and not re.search(rf"\b(?:to|towards?|return\w*) (?:the )?(?:{direction})\b", facts)
            ):
                issues[s.segment_id] = (
                    "The direction of travel conflicts with this leg of the journey. Keep its actual destination."
                )
        vehicle = r"\b(?:ship|vessel|boat|aircraft|helicopter|plane|train|truck|car)s?\b"
        if re.search(
            vehicle + r" (?:returned|arrived|came|took|collected|picked up|rescued)\b", text
        ) and not re.search(vehicle, facts):
            issues[s.segment_id] = (
                "Remove the unsupported vehicle. Give the documented rescue action and who was waiting, without inferring the means."
            )
        if (
            re.search(r"\bestimat\w*\b", facts)
            and re.search(r"\bmeasur(?:e|es|ing|ed)\b", text)
            and not re.search(r"\bmeasur\w*\b", facts)
        ):
            issues[s.segment_id] = (
                "Keep estimation distinct from direct measurement. Use 'estimate'."
            )
        if re.search(r"\bto (?:protect|shield|safeguard)\b", text) and not re.search(
            r"\b(?:protect|shield|safeguard)\w*\b", facts
        ):
            issues[s.segment_id] = (
                "Give the year, named subject and actual stakes. Drop inferred intentions."
            )
        # A distributed warning and a map of affected areas are separate
        # objects, even when the same team produced both of them.
        if len(lines) > 1:
            for m in re.finditer(
                r"\b(distributed|issued|delivered|sent|shared|published|released|presented) (?:an?|the|their|its) (.+?)(?: to | with | for | at | in |[.,!?]|$)",
                text,
            ):
                source = [f for f in lines if TRANSFER.search(f)]
                if source and terms(m[2]) and not any(terms(m[2]) & terms(f) for f in source):
                    issues[s.segment_id] = (
                        f"Use only the object actually {m[1]} in the corresponding fact. Do not combine objects from separate facts."
                    )
    return issues


TRANSFER = re.compile(
    r"\b(?:distributed|issued|delivered|sent|shared|published|released|presented)\b", re.I
)


def restore_predicates(draft, prior, claims):
    """Prefer a short approved proposition when a rewrite switches objects again.

    Only correct the lines previously flagged for these relations. Do this
    before timing, a fresh narrative review, and the audio integrity seal.
    """
    before = relation_edits(prior, claims)
    failed = relation_edits(draft, claims)
    revised = draft.model_copy(deep=True)
    for line in revised.segments[1:]:
        issue = before.get(line.segment_id, "")
        if not issue:
            continue
        if issue.endswith("Drop inferred intentions.") and line.segment_id in failed:
            prefix = re.split(r" to (?:shield|protect|safeguard) ", line.text, flags=re.I)[0]
            if len(prefix.split()) >= 5:
                line.text = prefix.rstrip(",.") + "."
            continue
        if issue.startswith("Use only the object") and line.segment_id in failed:
            match = TRANSFER
        elif issue.startswith("Keep estimation distinct"):
            match = re.compile(r"\bestimate\b", re.I)
        else:
            continue
        keys = [k for k in line.claim_ids if match.search(claims[k]["text"])]
        if len(keys) != 1:
            continue
        text = claims[keys[0]]["text"]
        if len(text.split()) > 26 or re.search(r"\b(?:not|never|unless|except)\b", text, re.I):
            continue
        # A team or tool can be described by its function without reading
        # an institutional acronym aloud. Preserve the action and recipient.
        text = re.sub(r"\b[A-Z]{3,}(?:-[A-Z]+)* (?=team\b|software\b)", "", text)
        text = re.sub(r"\butilized\b", "used", text)
        text = re.sub(r" as a (?:simple )?means to ", " to ", text)
        line.text = text
        line.claim_ids = keys
    return revised


def cadence_edits(draft, claims):
    """Catch a writer satisfying a word quota by padding almost every line to identical length."""
    middle = draft.segments[1:-1]
    if len(middle) < 6 or max(Counter(len(s.text.split()) for s in middle).values()) < 0.75 * len(
        middle
    ):
        return {}
    issues = relation_edits(draft, claims)
    first, last = draft.segments[0], draft.segments[-1]
    if first.claim_ids == last.claim_ids and not first.text.endswith("?"):
        issues[first.segment_id] = (
            "Open with a natural question, at most seven words. Make us wonder how. Save the outcome for the end."
        )
    for i, s in enumerate(middle):
        facts = " ".join(claims[k]["text"] for k in s.claim_ids)
        if s.segment_id in issues:
            continue
        if i == 0:
            issues[s.segment_id] = (
                "State the subject and original goal plainly, naming the place. Use an active verb."
            )
        elif re.search(
            r"\b(?:upon|within|soon|formal|successfully|eventually|distant|isolated)\b",
            s.text,
            re.I,
        ):
            issues[s.segment_id] = (
                "Cut the padding. Give one concrete step in the action and use the specific place or name in the claim. Keep this distinct from its neighbours."
            )
        if re.search(
            r"\b(?:to (?:initiate|begin|start|organize)|in order to)\b", s.text, re.I
        ) and not re.search(r"\b(?:purpose|in order|aim|goal|objective|mission)\b", facts, re.I):
            issues[s.segment_id] = (
                "Stop at the destination or observed result. No inferred intent or details from the following line."
            )
    for left, right in pairwise(middle):
        if issues.get(right.segment_id, "").startswith("Remove the unsupported vehicle") and any(
            "rescue" in claims[k]["text"].lower() for k in left.claim_ids
        ):
            issues[left.segment_id] = (
                "Establish who still needed help and precisely where. Save the rescue for the next line."
            )
            issues[right.segment_id] = (
                "Give the specific action to get them back. Who arranged the rescue and from where? Use a statement. Do not imply personal retrieval or specify a vehicle."
            )
    for hook in draft.hooks:
        if (
            hook.hook_id != draft.selected_hook_id
            and not hook.text.endswith("?")
            and any(
                re.search(r"\b(plan|ambition|objective|goal|aim)\b", claims[k]["text"], re.I)
                for k in hook.claim_ids
            )
        ):
            issues[hook.hook_id] = (
                "This is a goal, not an accomplished result. Ask a short question about the goal, at most seven words."
            )
    return issues


def unsupported_growth(short, edited, claims):
    """Find substantial invented detail added by a length correction.

    Ordinary synonyms are expected. A cluster of new descriptive words in a
    nearly doubled sentence merits returning to the original proposition.
    """
    if (
        not short.claim_ids
        or short.claim_ids != edited.claim_ids
        or len(edited.text.split()) < len(short.text.split()) + 6
    ):
        return False
    source = short.text + " " + " ".join(claims[k]["text"] for k in edited.claim_ids)
    known = {w[:5] for w in terms(source)}
    new = {w[:5] for w in terms(edited.text) if len(w) >= 5} - known
    return len(new) >= 3


def evidence_cut(short, edited, claims):
    """On failed expansion keep the arc, restoring exact actions from the approved pool.

    Each run of repeated beats about the same action gets one supported sentence.
    Require a fresh review of the resulting story. Never inherit an old approval.
    """
    if not all(set(s.claim_ids) <= claims.keys() for s in [*short.segments, *edited.segments]):
        return None
    initial = {s.segment_id: s for s in short.segments}
    changed = {
        s.segment_id
        for s in edited.segments
        if s.segment_id in initial
        and set(s.claim_ids) <= claims.keys()
        and unsupported_growth(initial[s.segment_id], s, claims)
    }
    if not changed:
        return None
    result = short.model_copy(deep=True)
    first, *middle, last = result.segments
    if first.claim_ids == last.claim_ids and not first.text.endswith("?"):
        alt = next(
            (
                h
                for h in result.hooks
                if h.claim_ids != last.claim_ids
                and any(set(h.claim_ids) & set(s.claim_ids) for s in middle)
                and len(h.text.split()) <= 8
            ),
            None,
        )
        if alt:
            result.selected_hook_id = alt.hook_id
            first.text, first.claim_ids = alt.text, alt.claim_ids.copy()
    kept = [first]
    previous = set()
    for index, segment in enumerate(middle):
        if len(segment.claim_ids) != 1:
            kept.append(segment)
            previous = set()
            continue
        fact = claims[segment.claim_ids[0]]["text"]
        words = terms(fact)
        # A second C number may paraphrase exactly the same event.
        if previous and words and len(words & previous) >= 0.68 * min(len(words), len(previous)):
            continue
        previous = words
        repeated = False
        if index + 1 < len(middle) and len(middle[index + 1].claim_ids) == 1:
            following = terms(claims[middle[index + 1].claim_ids[0]]["text"])
            repeated = bool(
                words
                and following
                and len(words & following) >= 0.68 * min(len(words), len(following))
            )
        if repeated or segment.segment_id in changed:
            segment.text = fact
            # Keep both actions in a long temporal clause but give each
            # its own natural delivery and caption boundary.
            split = re.fullmatch(r"After (.{28,}?), ([a-z].{25,}\.)", fact)
            if (
                split
                and re.search(r"\b(?:was|were|had|[a-z]+ed)\b", split[1])
                and not re.search(r"\b(if|may|might|could|reportedly|suggests?)\b", fact, re.I)
                and len(kept) + len(middle) - index < 11
            ):
                segment.text = split[1][0].upper() + split[1][1:] + "."
                kept.append(segment)
                segment = segment.model_copy(update={"text": split[2][0].upper() + split[2][1:]})
        kept.append(segment)
    kept.append(last)
    for i, segment in enumerate(kept, 1):
        segment.segment_id = f"S{i}"
        if i == 1 or i == len(kept):
            continue
        # Prefer spoken verbs. Never replace a measured quantity, comparison
        # or qualifier. Collapse a place name only after an exact destination.
        segment.text = re.sub(r"^Upon departing ", "After leaving ", segment.text)
        segment.text = segment.text.replace("impeded progress", "slowed progress")
        prev = kept[i - 2].text
        group = re.match(r"^The (?:team|crew|group|researchers|explorers|scientists) ", prev)
        if group and segment.text.startswith(group[0]):
            segment.text = "They " + segment.text[len(group[0]) :]
        location = re.search(
            r"\b(?:reach(?:ed)?|arriv(?:e|ed) in|returned to) ((?:[A-Z][\w-]+ ){1,2}[A-Z][\w-]+)\.$",
            prev,
        )
        if location:
            phrase = " from " + location[1] + " to "
            if phrase in segment.text and not segment.text.startswith(("From ", "After ")):
                segment.text = "From there, " + segment.text.replace(phrase, " to ", 1)
    result.segments = kept
    return Draft.model_validate(result.model_dump())


def overreach_edits(draft, claims, audio_error=""):
    """One focused edit for a demonstrably faulty, unpublished review cut."""
    issues = relation_edits(draft, claims)
    if not issues:
        return {}
    for s in draft.segments[1:]:
        if s.segment_id in issues or not s.factual:
            continue
        text = s.text.lower()
        facts = " ".join(claims[k]["text"].lower() for k in s.claim_ids)
        if audio_error.startswith(s.segment_id + ":") and "transcribed as" in audio_error:
            issues[s.segment_id] = (
                "This line failed speech recognition. Change the verb, avoid repeating the next line."
            )
        elif (
            "convert" in facts
            and (" into " in facts or (" from " in facts and " to " in facts))
            and not re.search(r"\b(?:convert|turn|chang|transform|break)\w*\b", text)
        ):
            issues[s.segment_id] = (
                "Preserve what is converted into what. Use plain language for the mechanism. Distinguish a change in ability from losing it."
            )
        elif "must" in text and "must" not in facts:
            issues[s.segment_id] = (
                "State the documented encounter without implying deliberate avoidance or necessity."
            )
        elif re.search(r"\bseason (?:start|end)\b", text):
            issues[s.segment_id] = (
                "Lead naturally with when it starts. Name the specific subject and origin."
            )
        elif re.search(r"\b[a-z]{13,}\b", text):
            issues[s.segment_id] = (
                "Make this action clear to a child without the technical term. Keep any uncertainty."
            )
        elif re.search(r"\b(?:home in on|return to|arrive at|head for)\b", text):
            issues[s.segment_id] = (
                "Keep the precise destination and degree of certainty in the cited fact."
            )
        elif re.search(r", [a-z]+s, and ", text):
            issues[s.segment_id] = "Keep specific names in lists. Do not broaden a subgroup."
        elif (
            not audio_error
            and len(s.text.split()) > 7
            and not {w for w in terms(text) & terms(facts) if len(w) >= 4}
        ):
            issues[s.segment_id] = (
                "Use the exact scope and outcome in the cited fact, with concrete details."
            )
    return issues


LINE_EDIT = """Give only the requested IDs. Edit each flagged sentence using only its cited facts. Preserve the event, exact place, actors, qualifiers and overall spoken length. No new motives, imagery, timings or quantities. No dangling adverbs. Be concrete and conversational.
S1 is a short curiosity question (4-7 words). The other spoken lines explain a step each, usually 9-17 words each. Keep them flowing and vary the lengths. Give specific details from their cited facts. Leave the outcome for the end. Never repeat the same idea. Keep the other sentences untouched."""


def line_request(draft, claims, issues):
    refs = {s.segment_id: s.claim_ids for s in draft.segments if s.segment_id in issues}
    spoken = set(refs)
    refs.update(
        {
            h.hook_id: h.claim_ids
            for h in draft.hooks
            if h.hook_id in issues and h.hook_id != draft.selected_hook_id
        }
    )
    used = {k for keys in refs.values() for k in keys}
    return dict(
        approximate_words=sum(
            len(s.text.split()) for s in draft.segments if s.segment_id in spoken
        ),
        story={s.segment_id: s.text for s in draft.segments},
        facts={k: c["text"] for k, c in claims.items() if k in used},
        lines={k: [ids, issues[k]] for k, ids in refs.items()},
    )


CHECK_EDITS = """Judge each listed ID against its cited facts and verbatim evidence. S1 also covers the ENTIRE sequence, title, teaser, and payoff. A question asserts only its premise. Allow a supported question answered in the story. Reject S1 if any implication, chronology or attribution fails. Distinguish observations from estimates, and actions involving different objects. Reject a changed scope or probability. Give brief specific reasons and fixes for failures. Uncertain fails. Evaluate each editorial dimension for the entire story even if only one decision is requested, from 0 (weakest) to 1 (strongest)."""


def edit_review(draft, body, changed):
    """Give the reviewer every line, plus evidence for the edited propositions."""
    targets = [s for s in draft.segments if s.segment_id in changed or s == draft.segments[0]]
    citations = {k for s in targets for k in s.claim_ids}
    excerpts = {}
    facts = {}
    for k, row in body["facts"].items():
        if k not in citations:
            facts[k] = row["text"]
            continue
        quotes = row["evidence"]
        excerpts.update({i: body["quotes"][i] for i in quotes})
        facts[k] = dict(
            text=quotes[0]
            if len(quotes) == 1 and excerpts[quotes[0]] == row["text"]
            else row["text"],
            evidence=quotes,
            risk=row["risk"],
            uncertainty=row["uncertainty"],
        )
    return dict(
        title=draft.title,
        teaser=draft.angle,
        sequence={s.segment_id: [s.text, s.claim_ids] for s in draft.segments},
        facts=facts,
        quotes=excerpts,
        assertions=[dict(id=s.segment_id) for s in targets],
    )


def anchor_time_clause(draft, claims):
    """Restore the explicit event after a time interval, before independent review.

    "People left two hours before exploding" silently changes the actor of
    the explosion. Only restore a single unambiguous, verbatim time anchor.
    """
    for s in draft.segments:
        match = re.search(
            r"\b(\d+ (?:minutes?|hours?|days?|weeks?|months?|years?) (?:after|before)) ([a-z]{4,})ing\.$",
            s.text,
            re.I,
        )
        if not match or not s.factual or not set(s.claim_ids) <= claims.keys():
            continue
        anchors = {
            phrase[1]
            for k in s.claim_ids
            for phrase in re.finditer(
                rf"\b{re.escape(match[1])} (the {re.escape(match[2])}(?:ion|ment|ure|al))(?=[.,;]|$)",
                display_numbers(claims[k]["text"]),
                re.I,
            )
        }
        if len(anchors) == 1:
            s.text = s.text[: match.start(2)] + anchors.pop() + "."
    return draft


def scope_request(draft, claims, issues, revised):
    """One copy of each passage, claim and sentence. Retain the complete context."""
    citations = {s.segment_id: s.claim_ids for s in draft.segments}
    quotes = {}
    lines = {}
    for key, item in revised.items():
        lines[key] = dict(
            fix=item.get("issue") or f"Drop unsupported details {item['omit']}",
            evidence=[quotes.setdefault(text, f"E{len(quotes) + 1}") for text in item["passages"]],
        )
    for key, row in issues.items():
        lines[key] = dict(fix=row["issue"])
        if key not in citations:
            lines[key]["original"] = row["line"]
        if key.startswith("H"):
            citations[key] = next(h.claim_ids for h in draft.hooks if h.hook_id == key)
    return dict(
        quotes={v: k for k, v in quotes.items()},
        facts={k: c["text"] for k, c in claims.items()},
        story={s.segment_id: s.text for s in draft.segments},
        citations=citations,
        lines=lines,
    )


SCOPE = """Correct only IDs listed under lines. Return one replacement string per key. First narrow each flagged C fact to the precise observation explicitly supported by a single linked E quote. Preserve scope and qualifiers. Use concrete physical details instead of abstract labels. No inferred precision, timing, purpose or success. Then edit each flagged S sentence using ONLY its cited facts as corrected. Tell a friend the story in sequence. Keep the overall word count similar. Vary sentence lengths and connect actions without repeating yourself. Signal 'usually', 'may' or 'can' explicitly whenever a limitation applies. Write a short curiosity question (4-7 words) for S1 or H keys. Other spoken lines are declarative. Use no abbreviations or digits in spoken lines. Prefer concrete actions over statistics. Use a 2-5 word title and one specific question for angle if requested. End with a real, vivid consequence. Do not add dialogue, speculation or stage directions."""


class SpokenLine(Model):
    text: str
    claim_ids: list[str]


class SpokenStory(Model):
    """Only ask the writer for editorial choices. Bind IDs and the opener locally."""

    title: str
    angle: str
    hooks: list[SpokenLine] = Field(min_length=3, max_length=3)
    body: list[SpokenLine] = Field(min_length=2, max_length=11)

    def draft(self, style):
        return Draft(
            title=self.title,
            angle=self.angle,
            structure={
                "chronology": "story",
                "mystery": "mystery",
                "comparison": "counterintuitive",
            }.get(style, "explanation"),
            voice="curious",
            hooks=[
                Hook(
                    hook_id=f"H{i}",
                    style="question" if h.text.endswith("?") else "statement",
                    **h.model_dump(),
                )
                for i, h in enumerate(self.hooks, 1)
            ],
            selected_hook_id="H1",
            segments=[
                Segment(segment_id=f"S{i}", factual=bool(line.claim_ids), **line.model_dump())
                for i, line in enumerate([self.hooks[0], *self.body], 1)
            ],
        )


WRITE = """Tell a friend a story in plain spoken English. Three different 4-7 word hooks, strongest first. Only the first is spoken. Continue in body with ten or eleven NEW sentences. Never repeat the opener or give away the ending in it. Aim near the requested total spoken words. Vary your rhythm deliberately. Mix a few punchy lines with longer flowing ones. Never add modifiers to hit a line length.
Show what is at stake, then walk us through changes with vivid concrete details. Move the story forward with every line. Save the decisive action or consequence for the ending. Avoid lists, slogans, summaries, jargon, generic hype and repeated actions.
Use only supplied claims. Attach exact C IDs to each line, including the premises of questions. Only pure transitions may have empty claim_ids. Preserve actors, scope, sequence, uncertainty, comparisons, numbers and units. Do not invent feelings, causes, motives, absolutes, quantities, dates or dialogue. Spell out supported quantities.
Title is a specific 2-5 word cover line naming the subject. Angle is a one-sentence teaser. Keep both grounded in the claims."""

CHECK = """Audit all C keys against their quoted passages. Check each title, angle, hook and spoken line against the cited C facts. Read S lines together for changing actors, timeline errors, causal implications or a promise left factually unanswered. Titles and teasers can use any verified fact. Allow conversational devices and faithful paraphrases. Reject material changes to scope, certainty, place, time, population, quantities or cause. Similar is not identical, some is not all. Could contribute does not mean provides. An observation doesn't establish frequency, precision, efficiency or success. Keep hypotheses tentative. Never transfer a general behavior to a specific subject. Uncertain fails. Give a concrete brief reason per ID, changed qualifier and possible fix when rejected. Score the selected story 0-1 for hook, continuity, retention, naturalness, visual potential, payoff and originality. Flag padding, repetition and weak payoff as editorial issues."""

EDIT = """Edit only the middle of the spoken story. Return up to four replacements with the exact existing S IDs and correct C IDs. Include any flagged singular/plural fix as a fifth edit when needed. Keep the opening and payoff intact. Leave other lines out of your response. Expand with a specific missing action, context, investigation or consequence from the facts. Never add length through official names, lists, acronyms, statistics or jargon. For shortening, recast the priority lines as vivid actions. Keep the year, the stakes and who did what. Avoid repeating anything in a neighboring line. Preserve uncertainty, chronology and quantity. No new causes, invented links or generic transitions. Use one or two conversational sentences per segment. Spell numbers out."""


class BeatEdits(Model):
    segments: list[Segment] = Field(min_length=1, max_length=5)


def narrative_order(draft, claims):
    """Keep background conditions and already completed actions off the event timeline.

    Only restore templates attested in a cited passage. Any changes still go
    through the same independent contextual review as the original narration.
    """
    edit = draft.model_copy(deep=True)
    for line in edit.segments[1:-1]:
        if not line.factual or not set(line.claim_ids) <= claims.keys():
            continue
        passages = [
            ref["excerpt"] for k in line.claim_ids for ref in claims[k].get("supporting", [])
        ]
        # Time spent in a place doesn't date its founding or construction.
        setting = re.match(r"^(The \w+|They) (?:established|set up|built) (\w+ \w+s)\b", line.text)
        if (
            setting
            and any(re.search(rf"\bspent in {setting[2]}\b", p, re.I) for p in passages)
            and not any(re.search(r"\b(established|set up|built)\b", p, re.I) for p in passages)
        ):
            line.text = f"{setting[1]} stayed in {setting[2]}" + line.text[setting.end() :]
        # "used tools that had been recovered" should never turn into
        # "recovered tools" as the next event after the recovery was over.
        action = re.match(
            r"^(The \w+|They) ([a-z]+ed) ([a-z]+s) (from|in|at|on|during)\b", line.text
        )
        if action:
            phrase = rf"\bused {action[3]} (?:that |which )?had been {action[2]} {action[4]}\b"
            if any(re.search(phrase, p, re.I) for p in passages):
                line.text = (
                    f"{action[1]} used {action[3]} that had been {action[2]} {action[4]}"
                    + line.text[action.end() :]
                )
    return edit


def tighten_links(draft, claims):
    """Remove echoed clauses across adjacent beats, retaining IDs for review."""
    edit = draft.model_copy(deep=True)
    for left, right in pairwise(edit.segments[1:]):
        if not left.factual or not right.factual:
            continue
        # An outcome preview immediately followed by the actual return.
        tail = re.search(r" and then return to the (?:\w+ )?(\w+)\.$", left.text)
        if tail and re.match(
            rf"^\w+ (?:head back|return) to the {tail[1]} (?:after|once|when)\b", right.text
        ):
            left.text = left.text[: tail.start()] + "."
        if left.claim_ids != right.claim_ids:
            continue
        # "… bees that produce wax. These bees produce wax that can …"
        # Keep the precise object in the first line and the modal in the second.
        echo = re.match(r"^These (\w+) (\w+) (\w+) that ((?:can|may|might|could) .+)", right.text)
        if echo and re.search(
            rf"\b{echo[1]} that {echo[2]} (?:\w+ )?{echo[3]}(?: at them)?\.$", left.text
        ):
            right.text = f"That {echo[3]} {echo[4]}"
        # Do not repeat a subject and its exact location on consecutive lines.
        loc = re.match(r"^([A-Z]\w+s) (wait|stay|remain) (in their \w+) (until .+)", right.text)
        if loc and re.match(rf"^{loc[1]} (?:wait|stay|remain) {loc[3]}\b", left.text):
            right.text = f"They {loc[2]} {loc[4]}"

    # Restore a dropped place/species modifier in a quantified introduction,
    # only when the exact longer noun phrase is in its own approved claim.
    if len(edit.segments) > 1:
        setup = edit.segments[1]
        match = re.match(r"^(\w+ of) ([a-z]+ [a-z]+s)\b", setup.text)
        if match and setup.factual and len(setup.claim_ids) == 1:
            fact = claims.get(setup.claim_ids[0], {}).get("text", "")
            names = set(
                re.findall(rf"\b{match[1].lower()} ((?:[A-Z][a-z]+ ){{1,3}}){match[2]}\b", fact)
            )
            if len(names) == 1:
                name = names.pop()
                if name.strip() not in edit.segments[0].text:
                    setup.text = setup.text[: match.start(2)] + name + setup.text[match.start(2) :]
    return edit


def duration_edit(draft, claims, target, measured=None):
    words = sum(len(s.text.split()) for s in draft.segments)
    seconds = measured or sum(speech_seconds(s.text) for s in draft.segments)
    if measured is None and 42 <= seconds <= 56.5:
        return None
    desired = round(words * target / seconds)
    used = {k for s in draft.segments[1:] for k in s.claim_ids}
    request = dict(
        seconds=round(seconds, 2),
        measured=measured is not None,
        target_seconds=target,
        current_words=words,
        change_total_words_by=desired - words,
        target_words=desired,
        story={s.segment_id: [s.text, s.claim_ids] for s in draft.segments},
        eligible_ids=[s.segment_id for s in draft.segments[1:-1]],
        facts={k: c["text"] for k, c in claims.items()},
        unused=list(k for k in claims if k not in used),
    )
    if desired < words:
        longest = sorted(draft.segments[1:-1], key=lambda s: -speech_seconds(s.text))[:4]
        request["priority"] = [s.segment_id for s in longest]
        request["combined_words_for_priority_lines"] = max(
            5 * len(longest), sum(len(s.text.split()) for s in longest) + desired - words
        )
        for line in draft.segments[1:-1]:
            evidence = " ".join(claims[k]["text"] for k in line.claim_ids if k in claims)
            mismatch = [
                word
                for word in re.findall(r"\b([a-z]{3,})s\b", line.text)
                if re.search(rf"\b(?:a|an|one) (?:\w+ ){{0,3}}{word}\b", evidence, re.I)
                and not re.search(rf"\b{word}s\b", evidence, re.I)
            ]
            if mismatch:
                request["check_singular_in_fact"] = {line.segment_id: mismatch}
                break
    return request


def apply_duration_edit(draft, edit, request):
    changes = {s.segment_id: s for s in edit.segments}
    if (
        len(changes) != len(edit.segments)
        or len(set(changes) - request.get("check_singular_in_fact", {}).keys()) > 4
        or not set(changes) <= set(request["eligible_ids"])
        or any(
            not s.claim_ids or not set(s.claim_ids) <= request["facts"].keys() or not s.factual
            for s in changes.values()
        )
    ):
        raise PackageError("invalid development or evidence reference")
    updated = draft.model_copy(deep=True)
    updated.segments = [changes.get(s.segment_id, s) for s in updated.segments]
    after = sum(len(s.text.split()) for s in updated.segments)
    if abs(after - request["target_words"]) >= abs(request["change_total_words_by"]):
        raise PackageError("duration edit did not advance toward the measured target")
    return Draft.model_validate(updated.model_dump())


def compact_review(body):
    """One exact copy per quotation. All claim checks and qualifiers remain explicit."""
    rows = {r["id"]: r for r in body["assertions"]}
    excerpts = {}
    claims = {}
    for k, c in body["source_passages"].items():
        ids = [excerpts.setdefault(t, f"E{len(excerpts) + 1}") for t in c["verbatim"]]
        claims[k] = dict(
            text=rows[k].get("text", c["verbatim"][0]),
            evidence=ids,
            risk=c["risk"],
            source=c["source"],
            uncertainty=c["uncertainty"],
        )
    return dict(
        subject=body["subject"],
        selected_hook=body["selected_hook"],
        sources=body["sources"],
        quotes={v: k for k, v in excerpts.items()},
        facts=claims,
        assertions=[
            {"id": k}
            if k in claims
            else {
                "id": k,
                "text": r["text"],
                "claim_ids": r["claim_ids"] if k not in {"title", "angle"} else "any",
            }
            for k, r in rows.items()
        ],
    )
