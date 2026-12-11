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


def quantities(text):
    result = set()
    pieces = re.findall(r"\d+(?:[.,]\d+)*|[a-z]+", text.casefold().replace("‑", " "))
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
