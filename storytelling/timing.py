"""Conservative, provisional speech timing and lossless subtitle token grouping."""

import re

from storytelling.grounding import INTEGER, expand_integers


def tokens(text):
    # Grouped integers retain measured outer word boundaries. Ambiguous
    # dates, decimals, signs and unexpanded units still require correction.
    if re.search(r"\d|[%=<>]|\b(?:km|kg|mph)\b", INTEGER.sub("", text)):
        raise ValueError("spoken normalization required: spell numbers and units out")
    return text.split()


def estimate(text, wpm=155):
    words = tokens(text)
    syllable_allowance = sum(max(0, len(re.sub(r"\W", "", w)) - 8) * 0.025 for w in words)
    pauses = len(re.findall(r"[.!?;:]", text)) * 0.25 + text.count(",") * 0.12
    return round(len(words) * 60 / wpm + pauses + syllable_allowance, 3)


def speech_seconds(text):
    """Planning proxy for af_kore at normal speed, including clause breaths.

    The previous three delivered masters ran at 2.4–2.9 words/second. Long
    technical words and short conversational ones need different allowances.
    Final acceptance always uses synthesized samples and encoded frames.
    """
    text = expand_integers(text)
    count = len(tokens(text))
    letters = len(re.findall(r"[a-z]", text, re.I))
    return round(
        0.12 * count
        + 0.05 * letters
        + 0.18 * len(re.findall(r"[.!?]", text))
        + 0.10 * text.count(","),
        3,
    )


def captions(segment, emphasis, *, balance=False):
    words = tokens(segment.text)
    groups = []
    start = 0
    while start < len(words):
        end = min(start + 5, len(words))
        if balance and len(words) - end == 1:
            # Avoid flashing an isolated final word. Prefer two complete
            # phrases, keeping articles and prepositions with their objects.
            end = start + 3
            if words[end - 1].casefold() in {
                "a",
                "an",
                "the",
                "of",
                "from",
                "in",
                "to",
                "is",
                "are",
            }:
                end -= 1
        # Avoid splitting adjacent capitalized words (names) where possible.
        if (
            end - start > 2
            and end < len(words)
            and words[end - 1][0].isupper()
            and words[end][0].isupper()
        ):
            end -= 1
        for i in range(start + 2, end):
            if words[i - 1].endswith((",", ".", "?", "!", ";")):
                end = i
                break
        selected = words[start:end]
        indices = [i for i, w in enumerate(selected) if w.strip(".,?!:;").casefold() in emphasis]
        groups.append(
            dict(
                group_id=f"{segment.segment_id}-G{len(groups) + 1}",
                segment_id=segment.segment_id,
                start_token=start,
                end_token=end,
                tokens=selected,
                text=" ".join(selected),
                emphasis_indices=indices,
                animation="pop_in" if indices else "active_word",
                scale=1.08 if indices else 1.0,
                role="spoken_caption",
                timing="pending_audio_alignment",
                max_lines=2,
            )
        )
        start = end
    return groups
