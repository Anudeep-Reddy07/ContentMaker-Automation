"""Truthful use of footage. Separate what a lens sees from what a claim proves."""

import re
from dataclasses import dataclass, field
from urllib.parse import unquote, urlsplit

from topics.assets import same_species, species_identity

ILLUSTRATIONS = {"action", "environment", "process"}
ROLES = ILLUSTRATIONS | {"direct", "archive", "explanatory", "subject_photo"}
GENERIC = set(
    [
        "the",
        "and",
        "with",
        "into",
        "inside",
        "along",
        "through",
        "where",
        "while",
        "from",
        "over",
        "under",
        "this",
        "that",
        "their",
        "very",
        "footage",
        "view",
        "scene",
        "looking",
        "close",
        "aerial",
        "background",
        "shot",
        "landscape",
        "stock",
        "video",
        "photo",
        "natural",
        "beautiful",
        "cinematic",
        "slow",
        "motion",
        "dramatic",
        "near",
        "outdoors",
        "people",
        "group",
    ]
)
IDENTIFIABLE = re.compile(
    r"\b(victim|protester|survivor|soldier|funeral|portrait|wounded|injured|refugee|rubble|wreckage|casualty|celebrity|dead body|bombing|massacre|riot|politician|war zone)s?\b"
)
NONLIVE = re.compile(
    r"\b(animat\w+|cartoon|illustration|render\w*|simulation|cgi|montage|generated|synthetic|gameplay|toy|3d|ai|loop|watermark|logo|timelapse of photos)\b"
)
HUMAN = re.compile(
    r"\b(man|men|woman|women|person|people|child|children|crowd|family|tourist|worker|girl|boy|performer|officer|scientist|crew member|hiker|sailor|diver|explorer)s?\b"
)
OBJECT = re.compile(
    r"\b(microscope|instrument|equipment|engine|gear|machine|crystal|sample|map|laboratory|computer|circuit|device|monitor|chart|screen|sensor|lens|telescope|wheel|camera|robot|cell|battery|compass|rope|hull|printing|typing|scanning|test tube)s?\b"
)
ANIMAL = re.compile(
    r"\b(animal|fish|whale|dolphin|shark|bear|wolf|fox|penguin|bird|eagle|ant|crab|monkey|ape|deer|cat|dog|horse|parrot|butterfl\w*|otter|cow|seal|bee|snake|insect|turtle|duck|frog|lizard|bat|elephant|spider|lion|zebra|tiger|jellyfish|primate|octopus|geese|flock|herd|predator|wildlife)s?\b"
)


def words(text):
    return {
        w.removesuffix("s") if len(w) > 4 and not w.endswith("ss") else w
        for w in re.findall(r"[a-z]{3,}", text.lower())
        if w not in GENERIC
    }


def label(asset):
    path = unquote(urlsplit(asset.get("source_page_url") or "").path).strip("/").split("/")[-1]
    return re.sub(
        r"[_/-]+",
        " ",
        " ".join([asset.get("title") or "", path, " ".join(asset.get("tags") or [])]),
    ).lower()


def historical(topic):
    return topic["category"].casefold() in {
        "history",
        "historical events",
        "real-life stories",
        "stories",
    } or topic.get("historical_event", False)


def identifies(asset, topic):
    """Never use a search term or CLIP class alone to certify named identity."""
    identity = species_identity(topic)
    name = topic["primary_subject"]
    caption = label(asset)
    if identity:
        return same_species(dict(asset, title=caption), identity)
    terms = words(name) - set(
        [
            "behavior",
            "behaviour",
            "migration",
            "discovery",
            "reproduction",
            "incident",
            "eruption",
            "expedition",
            "invention",
            "history",
            "development",
        ]
    )
    return bool(terms and terms <= words(caption))


def safe_substitute(asset, topic, role, concept, *, revision=3, representative=False):
    text = label(asset)
    if NONLIVE.search(text) or IDENTIFIABLE.search(text):
        return False
    place = (topic["primary_subject"] + " " + concept).lower()
    if any(
        re.search(rf"\b(?:{a})\b", place) and re.search(rf"\b(?:{b})\b", text)
        for a, b in (("antarctic[a]?", "arctic|greenland|iceland"), ("arctic", "antarctic[a]?"))
    ):
        return False
    if (
        revision >= 3
        and re.search(r"\b(?:aquarium|zoo|captive|enclosure|dolphinarium)\b", text)
        and not re.search(r"\b(?:aquarium|zoo|captiv\w*|enclosure|dolphinarium)\b", place)
    ):
        return False
    if role == "direct":
        return not historical(topic) and identifies(asset, topic)
    if role not in ILLUSTRATIONS:
        return False
    if revision >= 3 and representative:
        # A search result or a matching genus alone cannot certify the
        # species. The complete common name must occur in the credit.
        return bool(
            role == "action"
            and not HUMAN.search(text)
            and re.search(rf"\b{re.escape(concept)}s?\b", text)
            and not (set(ANIMAL.findall(text)) - set(ANIMAL.findall(concept)))
        )
    # An illustrative label cannot make an incompatible setting plausible.
    if (
        revision >= 2
        and historical(topic)
        and re.search(r"\b(?:antarctic[a]?|arctic|polar)\b", place)
    ):
        if re.search(
            r"\b(?:urban|downtown|riverfront|lake|tropical|palm|summer vacation|grassland|yacht|luxury|cruise ship)s?\b",
            text,
        ):
            return False
        if re.search(r"\b(?:coast|island|shore|islet)\b", concept) and not re.search(
            r"\b(?:ice|icebergs?|icy|snow\w*|glacier\w*|frozen|polar|antarctic[a]?)\b", text
        ):
            return False
    # Stock faces or identifiable victims cannot stand in for historical actors.
    if (
        HUMAN.search(text)
        and (historical(topic) or not HUMAN.search(concept))
        and not re.search(r"\bhands?\b", text)
    ):
        return False
    if ANIMAL.search(text) and not identifies(asset, topic):
        return False
    if (
        species_identity(topic)
        and words(concept) & words(species_identity(topic)[0])
        and not identifies(asset, topic)
    ):
        return False
    if historical(topic) and re.search(
        r"\b(?:wreck|reenactment|news|attack|police|military|evacuation|earthquake|disaster|explosion|protest|tsunami|flooding)\b|\b(?:19|20)\d\d\b",
        text,
    ):
        return False
    # A coastal landscape cannot illustrate navigation merely because it is blue.
    return role == "environment" or bool(words(text) & words(concept))


@dataclass
class Cue:
    query: str
    role: str
    ids: list[str] = field(default_factory=list)
    segments: list[str] = field(default_factory=list)
    representative: bool = False


def subject_views(topic, segments, claims, concepts):
    """Find camera subjects in an account of a population, habitat or activity.

    For example, the account of coastal bird migration may explicitly
    identify a particular bird in an observation. A labeled view of that
    bird is useful even without documentary footage of that exact journey.
    """
    if topic["category"] not in {"Animals", "Nature"} or species_identity(topic):
        return []
    subjects = set(ANIMAL.findall(topic["primary_subject"].lower()))
    if not subjects:
        return []
    names = {}
    stop = GENERIC | {
        "many",
        "several",
        "other",
        "more",
        "than",
        "large",
        "small",
        "these",
        "those",
        "once",
        "seen",
        "local",
        "some",
        "wild",
        "each",
        "young",
        "adult",
        "any",
        "all",
        "new",
        "first",
        "such",
        "both",
        "second",
        "have",
        "most",
        "were",
        "when",
        "only",
        "male",
        "female",
        "among",
        "for",
        "our",
        "few",
        "its",
        "larger",
        "species",
        "mixed",
        "one",
        "two",
        "three",
    }
    for key, claim in claims.items():
        body = claim["text"].lower()
        for e in claim.get("supporting", []):
            for match in ANIMAL.finditer(e["excerpt"].lower()):
                noun = match[1]
                if noun not in subjects or not re.search(rf"\b{noun}s?\b", body):
                    continue
                prev = re.search(r"\b([a-z][a-z-]{2,}) $", match.string[: match.start()])
                if prev and prev[1] not in stop and re.search(rf"\b{prev[1]}\b", body):
                    names.setdefault((prev[1], noun), []).append(key)
    views = []
    for (kind, noun), links in names.items():
        name = f"{kind} {noun}"
        if name == topic["primary_subject"].lower():
            continue
        ids = []
        for s in segments:
            if not s.claim_ids:
                continue
            context = (s.text + " " + concepts.get(s.segment_id + "a", "")).casefold()
            # A mention of a different named member must keep its identity.
            mentioned = {k for k, n in names if n == noun and re.search(rf"\b{k}\b", context)}
            if mentioned and kind not in mentioned:
                continue
            if set(links).intersection(s.claim_ids) or re.search(rf"\b{noun}s?\b", context):
                ids.append(s.segment_id)
        if ids:
            views.append(Cue(name, "action", list(dict.fromkeys(links)), ids, True))
    return sorted(views, key=lambda c: -len(c.segments))[:4]


def physical_settings(segments, concepts, topic):
    """Search the physical setting apart from the name of a particular event.

    Bind each alternative to the corresponding approved query. A second beat
    may use it only if that setting is explicit in the narration there too.
    Never turn a location into an identity or infer a new action from it.
    """
    locations = set(
        [
            "ocean",
            "sea",
            "island",
            "coast",
            "shore",
            "harbor",
            "ice",
            "glacier",
            "snow",
            "forest",
            "tree",
            "rainforest",
            "grassland",
            "savanna",
            "river",
            "wetland",
            "lake",
            "pond",
            "rock",
            "mountain",
            "cave",
            "volcano",
            "desert",
            "sand",
            "soil",
            "reef",
            "laboratory",
            "workshop",
            "factory",
            "underwater",
            "coral",
            "cloud",
        ]
    )
    spoken = {s.segment_id: words(s.text) for s in segments}
    # A search for an environment does not inherit an individual's name or a species.
    polar = bool(re.search(r"\b(?:antarctic[a]?|arctic|polar)\b", topic["primary_subject"], re.I))
    result = {}
    for key, term in concepts.items():
        if not key.endswith("e") or not (names := words(term) & locations):
            continue
        ids = [key[:-1]]
        for sid, explicit in spoken.items():
            # Use landscape terms with a sense fixed by a reviewed cue.
            if sid != key[:-1] and explicit & names - {"rock", "tree", "sand", "soil", "cloud"}:
                ids.append(sid)
        nouns = [w for w in term.lower().split() if words(w) & names]
        if not nouns:
            continue
        query = " ".join(nouns)
        if polar and names & {"island", "coast", "shore", "sea", "ocean"} and "ice" not in names:
            query = "polar " + query
        if len(query.split()) == 1 and query in {
            "ice",
            "snow",
            "tree",
            "rock",
            "sand",
            "soil",
            "cloud",
        }:
            continue
        if ANIMAL.search(query) or query in concepts.values():
            continue
        cue = result.setdefault(query, Cue(query, "environment"))
        cue.ids.append(key)
        cue.segments.extend(x for x in ids if x not in cue.segments)
    return list(result.values())


def cues(topic, segments, concepts, claims=None):
    """Group repeated ideas and retain explicit segment links across the edit."""
    result = {}
    subject = topic["primary_subject"].strip().lower()
    species = species_identity(topic)
    if species:
        subject = species[0].lower()
    if not historical(topic):
        result[subject] = Cue(subject, "direct")
    for key, term in concepts.items():
        # A writing model may confuse the poles. Drop the conflicting
        # modifier rather than searching for the opposite location.
        for home, opposite in (("antarctic[a]?", "arctic"), ("arctic", "antarctic[a]?")):
            if re.search(rf"\b{home}\b", subject):
                term = re.sub(rf"\b{opposite}\b", "", term).strip()
        if not words(term) or NONLIVE.search(term) or IDENTIFIABLE.search(term):
            continue
        if OBJECT.search(term):
            role = "process"
        elif key.endswith("e"):
            role = "environment"
        else:
            role = "action"
        if not historical(topic) and words(subject) and words(subject) <= words(term):
            role = "direct"
        cue = result.setdefault(term, Cue(term, role))
        cue.ids.append(key)
        cue.segments.append(key[:-1])
    for cue in result.values():
        if cue.role == "direct" and cue.query == subject:
            cue.segments = [s.segment_id for s in segments]
    for cue in subject_views(topic, segments, claims or {}, concepts):
        if cue.query != subject:
            result[cue.query] = cue
    return list(result.values()) + [
        c for c in physical_settings(segments, concepts, topic) if c.query not in result
    ]


def use_of(cue, topic, asset):
    """Stock paired with an incident, action or different locale needs a short label."""
    role = cue.role
    return dict(
        role=role,
        concept=cue.query,
        query_ids=cue.ids,
        segments=cue.segments,
        label=role in ILLUSTRATIONS
        and (
            historical(topic)
            or role != "environment"
            or topic["category"] in {"Geography", "Space"}
        ),
    )


def describe_subject(asset, topic):
    title = label(asset)
    if re.search(r"\b(map|diagram|infographic|chart|comparison|timeline)s?\b", title):
        role = "explanatory"
    elif asset.get("context_only"):
        role = "environment"
    elif asset["media_type"] == "video":
        role = "direct"
    elif (
        historical(topic)
        and asset.get("provider") not in {"pexels", "pixabay", "unsplash"}
        and (
            asset.get("event_image")
            or (asset.get("provenance") or {}).get("status") == "verified"
            or re.search(
                r"\b(archive|archival|negative|engraving|historic|expedition|lccn|expédition|18\d\d|19[0-8]\d)\b",
                title,
            )
            or identifies(asset, topic)
        )
    ):
        role = "archive"
    else:
        role = "subject_photo"
    return dict(
        role=role,
        concept=asset.get("context_only") or topic["primary_subject"],
        query_ids=[],
        segments=[],
        label=role == "environment",
    )


def validate_use(asset, topic, plan, segments, claims=None):
    use = asset.get("visual_use", {})
    role = use.get("role")
    if role not in ROLES:
        raise ValueError("unknown visual relationship")
    if not use["segments"]:
        if use != describe_subject(asset, topic):
            raise ValueError("misidentified subject source")
        return
    revision = plan.get("role_version", 1)
    allowed = cues(topic, segments, plan["concepts"], claims if revision >= 3 else None)
    cue = next((c for c in allowed if c.query == use["concept"]), None)
    if (
        not cue
        or use != use_of(cue, topic, asset)
        or not safe_substitute(
            asset, topic, role, cue.query, revision=revision, representative=cue.representative
        )
    ):
        raise ValueError("illustration outside reviewed narrative context")
    if role in ILLUSTRATIONS:
        ids = {key for seg in segments if seg.segment_id in cue.segments for key in seg.claim_ids}
        if (
            not ids
            or ids != set(asset["activity_claims"])
            or asset.get("context_only") != cue.query
        ):
            raise ValueError("illustration missing factual context")
