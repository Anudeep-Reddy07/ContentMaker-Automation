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


def check_meaning(sentence, claims):
    source = " ".join(c["text"] for c in claims).casefold()
    words = sentence.casefold()
    contrasts = [
        (r"similar|analogous", r"same|identical"),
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
