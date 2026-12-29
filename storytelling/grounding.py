"""Deterministic numerical guard supplementary to independent semantic review."""

import re
from decimal import Decimal

from topics.package import PackageError

SMALL = dict(
    zip(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ],
        range(20),
        strict=True,
    )
)
TENS = dict(
    zip(
        ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"],
        range(20, 100, 10),
        strict=True,
    )
)
SCALES = dict(hundred=100, thousand=1000, million=1000000, billion=1000000000)
INTEGER = re.compile(r"(?<!\S)(?:[1-9]\d{0,2}(?:,\d{3}){1,2}|[1-9]\d{0,8}|0)(?=[.!?,;:]?(?:\s|$))")
CARDINALS = {n: word for word, n in {**SMALL, **TENS}.items()}


def cardinal(n):
    if n in CARDINALS:
        return CARDINALS[n]
    for name, scale in reversed(SCALES.items()):
        if n >= scale:
            groups, rest = divmod(n, scale)
            return cardinal(groups) + " " + name + (" " + cardinal(rest) if rest else "")
    return CARDINALS[n - n % 10] + " " + CARDINALS[n % 10]


def spoken_integer(raw):
    n = int(raw.replace(",", ""))
    if "," not in raw and 1100 <= n <= 1999 and n % 100 >= 10:
        return cardinal(n // 100) + " " + cardinal(n % 100)
    return cardinal(n)


def expand_integers(text):
    """Only unambiguous, separate integer tokens. Keep canonical subtitles untouched."""
    return INTEGER.sub(lambda match: spoken_integer(match[0]), text)


def display_numbers(text):
    """Group a spoken multiword number only if it round-trips through the voice."""

    def normalize(match):
        words = match[0].lower().replace("-", " ")
        if " " not in words:
            return match[0]
        parts = words.split()
        if parts[0] in SMALL and 11 <= SMALL[parts[0]] <= 19 and parts[1] in TENS:
            num = 100 * SMALL[parts[0]] + int(next(iter(quantities(" ".join(parts[1:])))))
        else:
            num = int(next(iter(quantities(words))))
        if 0 < num < 1_000_000_000:
            for raw in (str(num), f"{num:,}"):
                if words == spoken_integer(raw):
                    return raw
        return match[0]

    number = "(?:" + "|".join({**SMALL, **TENS, **SCALES}) + ")"
    return re.sub(
        rf"(?<!\S){number}(?:[ -]{number})+(?=[.!?,;:]?(?:\s|$))", normalize, text, flags=re.I
    )


def quantities(text):
    result = set()
    raw = text.casefold().replace("‑", " ")
    # "$250 million" is 250,000,000, not two independent numbers.
    raw = re.sub(
        r"(?<![\w.])(\d{1,9})(?= (?:hundred|thousand|million|billion)\b)",
        lambda m: cardinal(int(m[1])),
        raw,
    )
    pieces = re.findall(r"\d+(?:[.,]\d+)*|[a-z]+", raw)
    value, total = 0, 0
    active = False

    def finish():
        if active:
            result.add(Decimal(total + value))

    for word in [*pieces, "END"]:
        if word in SMALL or word in TENS:
            value += SMALL.get(word, TENS.get(word, 0))
            active = True
        elif word in SCALES:
            if word == "hundred":
                value = max(1, value) * 100
            else:
                total += max(1, value) * SCALES[word]
                value = 0
            active = True
        elif word == "and" and active:
            continue
        else:
            finish()
            value, total, active = 0, 0, False
            if word[0].isdigit():
                result.add(Decimal(word.replace(",", "")))
    return result


def check_quantities(text, claims):
    allowed = set().union(*(quantities(c["text"]) for c in claims))
    if not quantities(text) <= allowed:
        raise PackageError("unsupported numerical assertion: value absent from approved claim text")


def numerical_gap(claim):
    """Find unsupported combinations and incompatible units in the exact citations."""
    values = quantities(claim["text"])
    if not values:
        return
    excerpts = [e["excerpt"] for e in claim["supporting"]]
    if not any(values <= quantities(s) for s in excerpts):
        return "Keep a single clearly supported observation with its time context. Drop extra dates or quantities absent from that same passage. Preserve any approximation."
    for line in excerpts:
        for miles, km in re.findall(
            r"\b(\d+(?:\.\d+)?)\s*(?:miles?|mi)\s*\(\s*(\d+(?:\.\d+)?)\s*(?:km|kilometers?)\b",
            line,
            re.I,
        ):
            if (Decimal(miles) in values or Decimal(km) in values) and abs(
                float(miles) * 1.609344 - float(km)
            ) > 1.31:
                return "The two units in the source disagree. Omit that measurement in both the fact and narration. Describe the documented physical events in vivid plain words instead."
