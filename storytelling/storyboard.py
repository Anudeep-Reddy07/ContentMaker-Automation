"""One writer, one independent reader. Visual ideas never become factual sources."""

import itertools
import re
from typing import Literal

from pydantic import Field

from storytelling.development import SpokenLine, SpokenStory
from storytelling.integrity import MeaningReview, digest
from storytelling.models import Draft, Model
from topics.package import PackageError

HOOK_WORDS = 14

DIRECT = """Tell ONE story to someone who knows nothing about this subject. Work in order.
Outline first. Choose a thread the claims can actually explain. Pick the most interesting detail and a payoff. Drop tangents, even impressive facts. The supplied angle is optional. No invented stakes.
In the spoken text use actual names from the approved claims. Three possible openings (only the first is spoken). Start with the NAME and an intriguing action or goal in at most 13 words. By sentence two establish who, where if relevant, and why the situation matters. Say a person's role or an object's function along with its name. Avoid anonymous 'a leader', 'an explorer', 'a creature'. Never assume the viewer sees a title or picture.
The first hook IS the first sentence. Continue it with new information, never restart the story. Write 6 to 9 connected beats in 105–118 body words, mixing shorter sentences with longer ones. A question can set up the next reveal. Each beat is one new step, a concrete picture for a new camera shot. Make us want to find out what happens next. One or two short conversational sentences per beat. Use everyday verbs and clear links between actions. Explain a technical idea through what we can see. Resolve the opening with a specific outcome in the last beat.
Paraphrase the notes. Never read them out. Avoid bureaucratic phrases like initiated, utilized, ambition of completing or upon departing. Explain places, equipment or formal names with their role, or leave the names out. Keep tense consistent. No recap, lecture, lists, unsupported superlatives, generic engagement or artificial suspense. Never pad with unverified color, dominance, speed, scale or frequency such as daily.
C IDs are unordered. Use only these propositions. Attach exact IDs to each line including implied premises and questions. Preserve actor, subgroup, uncertainty, units and chronology. Describe the observation. An increase in sightings doesn't establish prior absence. Co-occurrence doesn't prove cooperation. No invented causes, motives, senses, conditions or dialogue. Spell out numbers. Use a specific short cover title (2-5 words) identifying the subject and an accurate teaser as angle.
For the separate action and setting fields ONLY, supply two distinct illustrative footage searches (2-4 concrete English words). Vary the scenes. Include physical surroundings and subject where useful. Prefer details of equipment, moving objects or processes over people reenacting events. Use stock-friendly words. These search ideas never supply facts. The spoken story must retain proper names."""

READ = """ Also listen as a first-time viewer, using ONLY S lines in order (never rely on the title, notes, visuals or unused hooks). Answer all eight clarity checks. Can you identify the subject from the opening? Does each beat follow logically? Are unfamiliar terms introduced? Are situation and stakes established? What sustains curiosity? Does the ending resolve the setup? Does it avoid disconnected research notes? Is the language easy to follow aloud? For each give a specific short observation, the affected S ID and pass, warning or repair. Repair material confusion, missing links, scope or chronology problems and unresolved endings. Warn only on minor polish. Check physical details and agency. Seeing animals together doesn't establish teamwork, motives or how they located food. Give short precise reasons per factual decision. Flag any misleading illustrative query by its query ID in omit_visuals (e.g. S3a). Generic stock explicitly used as illustration is fine. Never treat queries as supporting evidence."""

FIX = """Edit only the listed IDs. Each replacement must be supported by that line's facts alone. Resolve the issue in context, keeping the story flowing. Introduce a subject by role before name. Use concrete spoken English, short declarative sentences, no new events or quantities, no causal inference. Opening (S1 or H) up to 13 words. Title 2-5 words, angle a short teaser. Keep all other lines similar in length. Don't repeat adjacent text."""


class Outline(Model):
    central_story: str = Field(min_length=8)
    takeaway: str = Field(min_length=5)
    interesting_detail: str = Field(min_length=5)
    setup: str = Field(min_length=5)
    turn: str = Field(min_length=5)
    payoff: str = Field(min_length=5)
    avoid: str


class Beat(SpokenLine):
    action: str
    setting: str


class AudienceStory(Model):
    outline: Outline
    title: str
    angle: str
    hooks: list[SpokenLine] = Field(min_length=3, max_length=3)
    body: list[Beat] = Field(min_length=2, max_length=11)

    def without_echo(self):
        """A model can repeat H1 as its first camera cue. Keep a single spoken copy."""
        hook = self.hooks[0]
        first = self.body[0]
        if (
            len(self.body) > 2
            and same_line(hook, first)
            and set(hook.claim_ids) == set(first.claim_ids)
        ):
            return self.model_copy(update={"body": self.body[1:]})
        return self

    def draft(self, style):
        return SpokenStory.model_validate(self.model_dump()).draft(style)

    def concepts(self, draft):
        """Preserve cue IDs through targeted edits. A stale cue is never silently rebound."""
        if len(self.body) + 1 != len(draft.segments):
            return {}
        result = {}
        for line, beat in zip(draft.segments[1:], self.body, strict=True):
            for suffix, term in (("a", beat.action), ("e", beat.setting)):
                term = " ".join(re.findall(r"[A-Za-z]+", term)[:6]).lower()
                if term and line.claim_ids and set(beat.claim_ids).intersection(line.claim_ids):
                    result[line.segment_id + suffix] = term
        return result


class Answer(Model):
    status: Literal["pass", "warning", "repair"]
    line: str
    note: str = Field(min_length=3)


class ListeningChecks(Model):
    subject: Answer
    progression: Answer
    accessible_terms: Answer
    context: Answer
    curiosity: Answer
    resolution: Answer
    connected_story: Answer
    simplicity: Answer


class ViewerReview(MeaningReview):
    clarity: ListeningChecks
    omit_visuals: list[str]


def anonymous_story(draft: Draft, claims, profile):
    """A missing protagonist throughout is a structural issue, not a bad individual pronoun."""
    if profile["format"] != "chronology":
        return False
    spoken = " ".join(s.text for s in draft.segments)
    roles = re.findall(
        r"\b(?:the|an?) (?:leader|explorer|inventor|president|scientist|captain|commander|engineer|pilot)\b",
        spoken,
        re.I,
    )
    names = {
        n.split()[-1]
        for c in claims.values()
        for n in re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", c["text"])
    }
    return (
        len(roles) > 1
        and names
        and not any(
            re.search(rf"\b{name}\b", spoken)
            for name in names
            if name not in {"Sea", "Island", "Bay", "State", "City"}
        )
    )


def limited_edits(changes, request):
    """Never apply an invalid proposal. Keep at most four valid unique line edits."""
    candidates = {}
    for line in changes.segments:
        if (
            line.segment_id in request["eligible_ids"]
            and line.claim_ids
            and set(line.claim_ids) <= request["facts"].keys()
            and line.factual
        ):
            candidates.setdefault(line.segment_id, line)
    return changes.model_copy(update={"segments": list(candidates.values())[:4]})


def copied_paragraphs(draft, claims):
    """Catch a writer reading back a sequence of fact cards as a paragraph."""
    notes = {" ".join(c["text"].casefold().split()) for c in claims.values()}
    issues = {}
    for s in draft.segments[1:]:
        line = " ".join(s.text.casefold().split())
        copied = sum(len(t) for t in notes if len(t.split()) >= 9 and t in line)
        if copied >= len(line) * 0.70 and len(line.split()) >= 23:
            issues[s.segment_id] = "Explain the action plainly. Do not concatenate the notes."
    return issues


def timing_scope(claim):
    """A passage describing a stay does not establish when construction began."""
    text = claim["text"]
    match = re.match(
        r"^After (.+?), (the \w+|they) (?:established|set up|built) (\w+ \w+s)\b", text, re.I
    )
    if match:
        passages = " ".join(r["excerpt"] for r in claim.get("supporting", []))
        if re.search(rf"\bspent in {match[3]}\b", passages, re.I) and not re.search(
            r"\b(established|set up|built)\b", passages, re.I
        ):
            return (
                match[1][0].upper()
                + match[1][1:]
                + ". "
                + match[2].capitalize()
                + " stayed in "
                + match[3]
                + text[match.end() :]
            )
    return text


def story_conflicts(draft, claims, profile):
    """Look for a repeated resolution and unattested hazards before paying a reader."""
    result = {}
    if profile["format"] in {"behavior", "discovery"}:
        from storytelling.content import inferred_as_fact

        extra = (
            r"coordinat\w*|cooperat\w*|team(?:ed|ing)? up|work\w* together",
            r"solitary|loners?|(?:feed|live|hunt|travel)\w* alone",
            r"daily|every day",
            r"dominat\w*|take over|taken over",
            r"odor|scent\w*|smell\w*|sniff\w*",
            r"trap(?:s|ped|ping)?|corner(?:s|ed|ing)?",
            r"jaws?|mouth\w*|bite\w*|snap\w*|chomp\w*",
        )
        for s in draft.segments:
            support = " ".join(claims[c]["text"] for c in s.claim_ids if c in claims).lower()
            if not support:
                continue
            if inferred_as_fact(s.text.lower(), support):
                result[s.segment_id] = (
                    "Preserve the uncertainty and original extent of the observation."
                )
            for terms in extra:
                pattern = rf"\b(?:{terms})\b"
                term = re.search(pattern, s.text.lower())
                if term and not re.search(pattern, support):
                    result[s.segment_id] = (
                        f"Remove unsupported behavior or detail ({term[0]}). Describe only the observation."
                    )
                    break
    if profile["format"] != "chronology":
        return result
    hazards = re.compile(
        r"\b(storm|wind|gale|fire|blizzard|hurricane|tsunami|lightning|explosion)s?\b", re.I
    )
    # A similar setting is not evidence of weather or a specific emergency.
    source = " ".join(c["text"] for c in claims.values())
    for s in draft.segments:
        if any(not re.search(rf"\b{m[1]}s?\b", source, re.I) for m in hazards.finditer(s.text)):
            result[s.segment_id] = "Remove unsourced hazards or weather, including figurative ones."
    payoff = draft.segments[-1].text
    for line in draft.segments[1:-2]:
        for hit in re.finditer(
            r"\b(return\w* home|surviv\w*|rescue[d]?|escap\w*|succeed\w*|won|safe and sound)\b",
            payoff,
            re.I,
        ):
            if re.search(rf"\b{hit[1]}\b", line.text, re.I) and re.search(
                r"\b(all|every|entire|everyone|finally|whole|safely)\b", line.text, re.I
            ):
                result[line.segment_id] = (
                    "The outcome is already the final beat. Show the earlier problem first."
                )
    return result


def chronology_edits(draft, claims):
    """Narrow inferences from completed actions and compound historical summaries."""
    defects = {}
    for s in draft.segments:
        citations = [claims[c] for c in s.claim_ids if c in claims]
        text = " ".join(timing_scope(c) for c in citations)
        passages = " ".join(t["excerpt"] for c in citations for t in c.get("supporting", []))
        if s is draft.segments[0] and re.search(
            r"\b(?:[A-Z][\w-]+ ){2,}(?:Expedition|Association|Organisation|Organization|Initiative|Institute)\b",
            s.text,
        ):
            defects[s.segment_id] = (
                "Open with the named person's role and goal, skipping the formal project title. Use the ordinary place name."
            )
        if any(timing_scope(c) != c["text"] for c in citations) and re.search(
            r"\b(?:built|set up|made|established|waiting for|erected)\b", s.text, re.I
        ):
            defects[s.segment_id] = (
                "Describe their living conditions. Do not date the start of a stay or assume what they were waiting for."
            )
        for action in re.finditer(
            r"\b(?:used|using) (\w+) (?:that |which )?had been (\w+ed)\b", passages, re.I
        ):
            if re.search(
                rf"\b{action[2]} (?:the |some )?{action[1]}\b", s.text, re.I
            ) and not re.search(
                rf"\b(?:used|using|in|on|with|aboard|the|their|some|previously|already) {action[2]} {action[1]}\b",
                s.text,
                re.I,
            ):
                defects[s.segment_id] = (
                    f"Show them using the {action[1]} that had already been {action[2]}. "
                    "Do not place the earlier action here. Keep the supported destination and explain why the situation is still unresolved."
                )
        # Organizing a response and personally returning are different claims.
        performed = re.search(
            r"\b(?:he|she|[A-Z][a-z]+) (?:\w+ly )?(went back|returned|rescued|brought|saved|launched|sailed|piloted|flew|drove|steered)\b",
            s.text,
        )
        if (
            re.search(r"\b(organized|arranged|coordinated)\b", text, re.I)
            and performed
            and not re.search(rf"\b{performed[1]}\b", text)
        ):
            defects[s.segment_id] = (
                "Describe the coordination, not personal travel. Do not invent a return, actor or vehicle. Don't repeat the previous action."
            )
        for m in re.finditer(
            r"\b(wooden|steel|rocky|metal|concrete|plastic|rubber|golden)\b", s.text, re.I
        ):
            if not re.search(rf"\b{m[1]}\b", text, re.I):
                defects.setdefault(
                    s.segment_id,
                    "Remove unverified materials and adjectives. Tell us what actually happened.",
                )
    return defects


def coordination_edit(draft, claims, story=None):
    """Separate the people still waiting from the response arranged on their behalf.

    Two overlapping accounts of help often lead a writer to invent a second trip.
    Split a supported location and the documented response across the same two
    citations. Only use affirmative, matching clauses, then review the whole edit.
    """
    errors = chronology_edits(draft, claims)
    for setup, action in itertools.pairwise(draft.segments[1:]):
        if (
            not errors.get(action.segment_id, "").startswith("Describe the coordination")
            or len(setup.claim_ids) != 1
            or len(action.claim_ids) != 1
        ):
            continue
        left, right = (claims[s.claim_ids[0]]["text"] for s in (setup, action))
        where = re.search(
            r"\bthe remaining (\w+) (stationed|stuck|stranded|waiting|trapped) ((?:on|in|at|near) [\w -]+)\.$",
            left,
        )
        if not where or left.split()[0] != right.split()[0]:
            continue
        people, condition, location = where.groups()
        response = re.fullmatch(
            rf"([A-Z][\w -]*? (?:organized|arranged|coordinated) [\w -]+ to (?:retrieve|help|reach|evacuate|rescue)) the {people} (?:left|{condition}) {location}(?:, (?:ensuring|allowing|bringing) [\w -]+)?\.",
            right,
        )
        if (
            not response
            or re.search(
                r"\b(?:no|not|never|may|might|could|reportedly|possibly|allegedly|perhaps|likely)\b",
                left + " " + right,
                re.I,
            )
            or action is draft.segments[-1]
        ):
            continue
        edited = draft.model_copy(deep=True)
        lines = {s.segment_id: s for s in edited.segments}
        if condition == "stationed":
            condition = "still"
        lines[setup.segment_id].text = f"The remaining {people} were {condition} {location}."
        lines[action.segment_id].text = response[1] + " them."
        # A repair may turn a setback into two consecutive accounts of the
        # same stay. Preserve the writer's account of the setback, trimming
        # unsupported modifiers before the next independent review.
        if story and len(story.body) == len(draft.segments) - 1:
            for i, (a, b) in enumerate(itertools.pairwise(edited.segments[1:])):
                before = story.body[i]
                if (
                    a.claim_ids == b.claim_ids == before.claim_ids
                    and re.search(r"\bstayed\b", a.text)
                    and re.search(r"\b(?:lived|stayed|remained)\b", b.text)
                    and re.search(r"\bleaving\b", before.text)
                ):
                    a.text = before.text
                    polish_edit(edited, {a.segment_id}, claims)
        # When the cut lost the route of a journey, restore its concrete
        # obstacle or starting point from a matching destination clause.
        for line in edited.segments[1 : edited.segments.index(lines[setup.segment_id])]:
            if len(line.claim_ids) != 1 or re.search(
                r"\b(?:across|from|through|over|not|never)\b", line.text
            ):
                continue
            fact = claims[line.claim_ids[0]]["text"]
            path = re.search(
                r"\b((?:across|through|from|over) (?:the )?[a-z]+ [a-z]+) (to (?:reach )?[\w -]+)\.$",
                fact,
            )
            if (
                path
                and line.text.endswith(" " + path[2] + ".")
                and re.search(
                    r"\b(?:travell?ed|walked|navigated|arrived|sailed|crossed|journeyed|rowed|rode|used)\b",
                    line.text,
                )
                and not re.search(
                    r"\b(?:not|may|might|possibly|could|never|likely|instead)\b", fact
                )
            ):
                line.text = line.text.removesuffix(path[2] + ".") + path[0]
        return edited
    return None


def polish_edit(draft, lines, claims):
    """Trim unsupported modifiers introduced by a repair. The reader still checks every line."""
    for s in draft.segments:
        if s.segment_id not in lines or not s.claim_ids:
            continue
        facts = " ".join(claims[k]["text"] for k in s.claim_ids)
        for modifier in re.findall(
            r"\b(wooden|steel|rocky|metal|plastic|rubber|golden) (?=\w)", s.text
        ):
            if not re.search(rf"\b{modifier}\b", facts, re.I):
                s.text = re.sub(rf"\ba {modifier} (?=[aeiou])", "an ", s.text)
                s.text = s.text.replace(" " + modifier + " ", " ")
        # A destination does not establish a motive for the journey.
        motive = re.search(
            r" (?:for|seeking|in search of) (?:permanent |temporary )?(shelter|refuge|safety|food|water|supplies)\.$",
            s.text,
            re.I,
        )
        if (
            motive
            and not re.search(rf"\b{motive[1]}\b", facts, re.I)
            and re.search(r"\b(?:to reach|towards?|reached|arrived at|returned to)\b", s.text)
        ):
            s.text = s.text[: motive.start()] + "."
        if s is draft.segments[0]:
            if re.search(r"\b(?:expedition|mission|journey)\b", facts, re.I):
                s.text = re.sub(
                    r"\bled a (?:journey|mission|expedition) to\b", "set out to", s.text
                )
            if re.search(r"\bcrossing\b", facts, re.I):
                s.text = s.text.replace("walk across", "cross")
            # A formal expedition name can carry the only identification of a
            # region. Keep it even when the formal title is dropped.
            regions = set(re.findall(r"\bTrans-([A-Z][a-z]+)\b", facts))
            if len(regions) == 1:
                region = regions.pop()
                excerpts = " ".join(
                    ref["excerpt"] for k in s.claim_ids for ref in claims[k].get("supporting", [])
                )
                if re.search(rf"\b{region}\b", excerpts):
                    s.text = re.sub(
                        r"\bthe (?:icy |frozen |entire )?continent\b",
                        f"the {region} continent",
                        s.text,
                    )
            for h in draft.hooks:
                if h.hook_id == draft.selected_hook_id:
                    h.text = s.text
    return draft


def same_line(first, second):
    return re.findall(r"\w+", first.text.lower()) == re.findall(r"\w+", second.text.lower())


def notes_instead_of_story(draft, claims, profile):
    """One structural rewrite only for a copied outline with a broken chronology."""
    defects = story_conflicts(draft, claims, profile)
    if len(defects) < 2:
        return False
    text = " ".join(x.text for x in draft.segments).casefold()
    return (
        sum(len(c["text"].split()) >= 10 and c["text"].casefold() in text for c in claims.values())
        >= 2
    )


def clarity_defects(draft, review=None):
    """Only high confidence mechanical failures. A link need not repeat a noun."""
    defects = {}
    opening = draft.segments[0]
    if re.match(
        r"^(?:they|he|she|his|her|their|them|this|these|those|its|it (?!took|was (?:a|the) ))\b|"
        r"^(?:how|why|where|when|what) (?:can|do|did|would|could|are|were|was|is) (?:they|he|she|it|these|those)\b",
        opening.text.strip(),
        re.I,
    ):
        defects[opening.segment_id] = "Name the subject and action before using a pronoun."
    for first, second in itertools.pairwise(draft.segments):
        if same_line(first, second):
            defects[second.segment_id] = "The previous line already says this. Advance the action."
    final = draft.segments[-1]
    if not final.claim_ids or final.text.endswith("?"):
        defects[final.segment_id] = "Resolve the opening with a supported outcome."
    seen = {s.segment_id for s in draft.segments}
    if review:
        for key, answer in review.clarity.model_dump().items():
            if answer["status"] == "repair":
                if answer["line"] not in seen:
                    raise PackageError("reader repair points to unknown line")
                defects[answer["line"]] = key + " " + answer["note"]
    return defects


def echoed_action(draft):
    """Two descriptions of one operation can bury the reason it was needed."""
    issues = {}
    body = draft.segments[1:]
    for a, b in itertools.pairwise(body):
        for m in re.finditer(
            r"\b(?:a|the|an) (\w+ (?:operation|attempt|procedure|campaign|mission|investigation|project))\b",
            a.text,
            re.I,
        ):
            if re.search(rf"\b{m[1]}\b", b.text, re.I):
                issues[a.segment_id] = (
                    "Establish who still has a problem, where and why, using this line's facts. Leave the response to the next line."
                )
                issues[b.segment_id] = (
                    "Name who organized the response and how, in active everyday speech. Save the outcome for the ending. Avoid the repeated phrase "
                    + m[1]
                    + "."
                )
    return issues


def approved_direction(story, draft, review, style):
    proposed = story.concepts(draft)
    return dict(
        role_version=3,
        format=style,
        outline=story.outline.model_dump(),
        script_digest=digest(draft.model_dump()),
        concepts={k: v for k, v in proposed.items() if k not in review.omit_visuals},
    )


def check_direction(package, draft):
    from topics.visual_roles import validate_use

    plan = package["editorial_plan"]
    review = ViewerReview.model_validate(package["full_review"])
    Outline.model_validate(plan["outline"])
    if (
        plan["script_digest"] != digest(draft.model_dump())
        or plan["format"] != package["story_profile"]["format"]
        or clarity_defects(draft, review)
        or set(plan["concepts"]).intersection(review.omit_visuals)
    ):
        raise PackageError("unresolved or stale narrative review")
    for item in package["brief"]["media"].values():
        validate_use(
            item, package["brief"]["topic"], plan, draft.segments, package["brief"]["claims"]
        )
