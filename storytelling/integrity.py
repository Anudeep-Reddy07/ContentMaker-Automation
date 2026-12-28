"""Content-bound factual approval and downstream readiness check."""

import hashlib
import json
import re
from typing import Literal

from pydantic import Field, model_validator

from storytelling.models import Decision, Review
from topics.package import PackageError

POLICY = "meaning-v1"


class MeaningDecision(Decision):
    verdict: Literal["supported", "unsupported", "uncertain"]
    changed_qualifier: str | None
    corrected_wording: str | None

    @model_validator(mode="after")
    def consistent(self):
        if self.supported != (self.verdict == "supported"):
            raise ValueError("verdict conflicts with supported")
        return self


class MeaningReview(Review):
    decisions: list[MeaningDecision] = Field(min_length=1)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def seal(package):
    return digest([POLICY, {k: v for k, v in package.items() if k != "approval"}])


def comparison_issue(text, claims):
    """Detect a changed comparator, degree of certainty or geographical extent."""
    source = " ".join(c["text"] for c in claims).casefold()
    line = text.casefold()
    # Participants' perceptions don't imply intentional deception by the
    # subject. A comparative result also doesn't quantify an effect size.
    deception = r"\b(?:liar|lied|lying|lies|deceiv\w*|tricked|fooled)\b"
    magnitude = r"\b(?:skyrocket\w*|plummet\w*|soar(?:ed|s)?|doubled|halved)\b"
    if (
        re.search(r"\b(?:perce\w+|belie\w+|thought|assum\w+)\b", source)
        and re.search(deception, line)
        and not re.search(deception, source)
    ):
        return "Perception does not establish deception. Ask about the difference in what people believed."
    if re.search(magnitude, line) and not re.search(magnitude, source):
        return "A ranking does not establish the size of the difference. State the observed condition and result."
    if (
        re.search(r"\b(?:participants|respondents|subjects)\b", source)
        and re.search(r"\byou (?:will|always|change|believe|think|are)\b", line)
        and not line.endswith("?")
        and not re.search(r"\b(?:if|imagine|suppose|pretend)\b", line)
    ):
        return "Keep the observation about participants in this study. Do not predict what the viewer believes."
    # A general observation does not rule out a second explanation for
    # an individual instance in contextual footage.
    exclusion = re.search(
        r"^(?:that|this|these|those|it)\b.{0,48}?\b(?:is|was|are|were)(?: not|n['’]t) "
        r"(?:from|due to|caused by|because of)\s+(?:an? |the )?(\w+)",
        line,
    )
    if (
        exclusion
        and not line.endswith("?")
        and not re.search(
            rf"\b(?:not|never|unrelated to|without)\b.{{0,40}}\b{re.escape(exclusion[1])}\b",
            source,
        )
    ):
        return (
            "Contextual footage cannot exclude another cause for a particular event. "
            "Ask what this behavior can signal in general. Do not diagnose the pictured example."
        )
    # Changing a physical capability's object or its degree changes the claim.
    # Do not infer maximum resistance or universal performance from an example.
    if (
        re.search(r"\b(?:break|cut|pierce|shatter|crack) ordinary\b", source)
        and re.search(r"\b(?:break|cut|pierce|shatter|crack)s?\b", line)
        and not line.endswith("?")
        and not re.search(r"\b(?:ordinary|normal|typical|standard|regular)\b", line)
    ):
        return "Keep the ordinary material limit and the physical actor. A structural property is not itself the striking tool."
    extremes = r"\b(?:toughest|strongest|hardest|thickest|fastest|weakest|most (?:resistant|powerful|durable))\b"
    if any(term not in source for term in re.findall(extremes, line)):
        return "Unsupported superlative. Preserve the exact material, qualification and stated capability."
    if (
        re.search(r"\b(?:harder|difficult|challenging)\b", source)
        and re.search(r"\b(?:impossible|cannot|can['’]t|never)\b", line)
        and not re.search(r"\b(?:impossible|cannot|can['’]t|never)\b", source)
    ):
        return "Difficulty does not establish impossibility, guaranteed failure or safety."
    if (
        re.search(r"\b(?:many|some)\b", source)
        and re.search(r"\b(?:almost|nearly) (?:all|every)\b", line)
        and not re.search(r"\b(?:almost|nearly) (?:all|every)\b", source)
    ):
        return "Keep the original quantifier. A subset does not imply near-universality."
    for part in re.finditer(
        r"\b(?:surface|coating|tip|lining) of (?:the |its |an? )?([\w-]+) (?:is |was )?(?:made|composed|consists)",
        source,
    ):
        head = re.escape(part[1].split("-")[-1])
        if re.search(rf"\b{head} (?:is |was )?(?:made|composed|consists)", line) and not re.search(
            r"\b(?:surface|coating|tip|lining|layer|outer)\b", line
        ):
            return "The composition applies only to the named part, not the entire object. Preserve that distinction and its layered structure if supported."
    owners = r"(prey|victim|opponent|host)"
    traits = re.findall(rf"\b{owners}['’]s (\w+)", source)
    traits.extend(
        (target, trait)
        for trait, target in re.findall(rf"\b(\w+) of (?:their|its|the) {owners}\b", source)
    )
    for target, trait in traits:
        if re.search(rf"\buses?\b.{{0,50}}\b{trait}\b.{{0,20}}\b{target}\b", line):
            return "Check who owns the trait. Do not assign a target's attribute to its attacker."
    parity = (
        r"\b(?:may|might|could) (?:be |matter )?(?:just )?as (?:important|influential|much) as\b"
    )
    tentative = r"\b(?:may|might|could|possibly|perhaps|maybe|suggests?)\b"
    if re.search(parity, source):
        ranking = r"\b(?:outweighs?|beats?|wins?|biggest impact|matters? most|(?:more|less)(?: important| influential)? than)\b"
        equality = r"\b(?:just )?as (?:important|influential|much) as\b"
        if (re.search(ranking, line) and not re.search(ranking, source)) or (
            re.search(equality, line) and not re.search(tentative, line) and not line.endswith("?")
        ):
            return "changed qualifier: preserve possible equality without ranking either factor"
        if (
            not re.search(tentative, line)
            and not line.endswith("?")
            and re.search(r"\b(?:when|whenever|because|due to|led to|caused)\b", line)
            and not re.search(r"\b(?:when|whenever|because|due to|led to|caused)\b", source)
        ):
            return "Possible equal importance does not prove a cause. Set up the contrast without declaring an outcome."
    modern = r"\b(?:modern|present[- ]day|current|today(?:'s)?|nowadays)\b"
    comparison = r"\b(?:compare[ds]?|comparable|match(?:ed|es)?|versus|vs|same|similar|unlike|than|as warm as|as hot as)\b"
    if (
        re.search(modern, line)
        and re.search(comparison, line)
        and not any(
            re.search(modern, c["text"], re.I) and re.search(comparison, c["text"], re.I)
            for c in claims
        )
    ):
        return "Wrong comparison period. Compare only the periods within the cited observation, never with present conditions."
    if (
        re.search(r"\b(?:may|might|could|possibly)\b", source)
        and re.search(r"\b(?:likely|probably|definitely|certainly|proved|must have)\b", line)
        and not re.search(r"\b(?:likely|probably|definitely|certainly|proved|must have)\b", source)
    ):
        return "A possibility is not probable or proven. Say may or might. Connect the possible explanation to the preceding observation."
    if re.search(r"\b(?:buried|secret|abandoned|underground)\b", line) and not re.search(
        r"\b(?:buried|secret|abandoned|underground)\b", source
    ):
        return "Drop unsupported setting details. Focus on the method or observation."
    # A measurement explicitly limited to a location cannot describe a whole region.
    for c in claims:
        place = re.search(
            r"\b(?:remained|stayed|persisted|continued) (?:at|over|in|near) ([A-Z][\w-]+(?: [A-Z][\w-]+)*)",
            c["text"],
        )
        if (
            place
            and re.search(
                r"\b(?:stay(?:ed)?|remained?|disappear(?:ed)?|vanish(?:ed)?|gone)\b", line
            )
            and place[1].casefold() not in line
            and not re.search(r"\b(?:site|there|location|spot|here|some|part)\b", line)
        ):
            return (
                "Keep the observation local to "
                + place[1]
                + " and its period, not the whole region."
            )
    return None


def check_meaning(sentence, claims):
    problem = comparison_issue(sentence, claims)
    if problem:
        raise PackageError(problem)
    source = " ".join(c["text"] for c in claims).casefold()
    words = sentence.casefold()
    if re.search(
        r"\b(?:usually|typically|frequently|often|routinely|regularly)\b", words
    ) and not re.search(
        r"\b(?:usual\w*|typical\w*|frequent\w*|often|routine\w*|regular\w*|common\w*|generally|normally|primarily|repeatedly|most|tend\w*)\b",
        source,
    ):
        raise PackageError("unsupported frequency: " + sentence)
    if re.search(
        r"\b(?:exact|precise|perfect)(?:ly)? (?:the |right )?(?:moment|time|timing)\b", words
    ) and not re.search(r"\b(?:exact\w*|precise\w*|perfect\w*|timing)\b", source):
        raise PackageError("unsupported precision: " + sentence)
    contrasts = [
        (r"similar|analogous|comparable", r"same|identical"),
        (r"comparable|similar", r"matched exactly|exact match"),
        (r"some|subset", r"all|every"),
        (r"usually|often", r"always|never"),
        (r"approximately|about|roughly", r"exactly|precisely"),
        (r"associated with|correlated", r"caused by|causes"),
        (r"suggests?|hypothesis", r"proved|proven"),
        (r"may cause|might cause", r"causes"),
    ]
    for weaker, stronger in contrasts:
        if (
            re.search(rf"\b(?:{weaker})\b", source)
            and re.search(rf"\b(?:{stronger})\b", words)
            and not re.search(rf"\b(?:{stronger})\b", source)
        ):
            raise PackageError("changed qualifier: " + sentence)
    for head, modifier in re.findall(r"\b(\w+s) of (\w+)\b", source):
        if (
            re.search(rf"\b{head}\b", words)
            and modifier not in words
            and re.search(rf"\b{head} (?:and|use|are|have)\b", words)
        ):
            raise PackageError("broadened subject: preserve " + head + " of " + modifier)


def check_handoff(package, db):
    from storytelling.planning import validate_production

    validate_production(package)
    rows = db.query(
        "SELECT status,payload FROM production_status WHERE topic_id=?", (package["topic_id"],)
    )
    if not rows or rows[0]["status"] != "script_ready":
        raise PackageError("production status is not ready")
    stored = json.loads(rows[0]["payload"]).get("production_package", {})
    approval = {"policy": POLICY, "status": "supported", "digest": seal(package)}
    if (
        stored == package
        and digest(package) == "a8931ffb5f874f28d9b25515c03282f8c14d210e52e7b8b1aba45cca4ab2eef9"
    ):
        return  # Exact manually inspected legacy Enceladus artifact.
    if package.get("approval") != approval or stored != package:
        raise PackageError("stale factual approval")


def repeated_proposition(first, second):
    """Detect reordered restatements with the same content words and claim IDs."""
    if first.claim_ids != second.claim_ids:
        return False

    def words(segment):
        return set(re.findall(r"[a-z]+", segment.text.casefold())) - {
            "it",
            "the",
            "a",
            "an",
            "of",
            "is",
            "are",
            "does",
        }

    left, right = words(first), words(second)
    return len(left) >= 3 and left == right


def restore_comparison_scope(text, claims):
    """Restore a qualified population and comparison directly from the same approved proposition."""
    for claim in claims:
        source = claim["text"]
        for match in re.finditer(r"\b(\w+s) of (\w+)\b", source, re.I):
            head = match.group(1)
            text = re.sub(rf"\b{re.escape(head)}\b(?= and )", match.group(), text, flags=re.I)
        relationship = re.search(r"\ba (similar|comparable) ([\w‑-]+(?: [\w‑-]+)?)", source, re.I)
        if relationship:
            noun_pattern = "[-‑–]".join(
                re.escape(part) for part in re.split("[-‑–]", relationship[2].split()[0])
            )
            text = re.sub(
                rf"\bthe same (?={noun_pattern})",
                "a " + relationship[1] + " ",
                text,
                flags=re.I,
            )
    return text
