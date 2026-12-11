"""Conservative claim-risk floors and configurable evidence acceptance."""

import re


def risk_floor(text):
    value = text.lower()
    if re.search(r"\b(cure|dosage|treats|safe to|prevents disease)\b", value):
        return "high_risk"
    if re.search(r"\b(alien life|supernatural|miracle|impossible|proves that)\b", value):
        return "extraordinary"
    if re.search(r"\b(disputed|controversial|alleged|speculat)\w*", value):
        return "disputed"
    if re.search(r"\b(today|recently|newly|this year)\b", value):
        return "recent"
    if re.search(
        r"\d|\b(first|largest|fastest|oldest|only|record|faster than|most|hundred|hundreds|thousand|million|billion|percent|third|half|three|four|five|six|seven|eight|nine|ten)\b",
        value,
    ):
        return "quantitative"
    return "ordinary"


def decide(text, declared, sources, independent, mode):
    levels = ["ordinary", "quantitative", "recent", "extraordinary", "disputed", "high_risk"]
    risk = max([declared, risk_floor(text)], key=levels.index)
    reliable = [s for s in sources if s.reliability_tier <= 2 and not s.reliability_warnings]
    authoritative = [s for s in reliable if s.reliability_tier == 1]
    if mode == "strict":
        accepted = independent >= 2
    elif risk == "ordinary":
        accepted = bool(reliable)
    elif risk == "quantitative":
        accepted = any(s.primary_document for s in authoritative) or independent >= 2
    elif risk == "high_risk":
        accepted = len(authoritative) >= 2 and independent >= 2
    else:
        accepted = independent >= 2
    return (
        risk,
        accepted,
        f"{mode} policy; risk={risk}; reliable sources={len(reliable)}; independent origins={independent}; exact excerpt and entailment required",
    )
