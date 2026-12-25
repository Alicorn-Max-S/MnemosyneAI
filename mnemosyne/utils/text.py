"""Small text helpers."""

import re


def wording(text: str) -> str:
    """Reduce a text to its words, so that two notes can be compared word for word."""
    return " ".join(re.findall(r"\w+", text.casefold()))
