"""Small text helpers."""

import re

_STRAIGHT_QUOTES = str.maketrans("‘’‚ʼ“”„", "''''\"\"\"")
_OPENING = re.compile(r"^[\"'(\[{«¿¡–—]+")
# A question mark stays: asking is not stating. So do quotes after a digit, which
# are feet and inches, and symbols such as the ones in "C++" and "5%".
_CLOSING = re.compile(r"(?:[.,;:!…)\]}»–—]|(?<![\d\"'])[\"']+)+$")


def wording(text: str) -> str:
    """Reduce a text to its words, so that two notes can be compared word for word.

    Ignores case, spacing, quotation marks and sentence punctuation. Everything
    else can carry meaning and is kept. Returns "" when nothing is left, which
    says nothing about whether two texts are the same.
    """
    words = text.translate(_STRAIGHT_QUOTES).casefold().split()
    stripped = (_CLOSING.sub("", _OPENING.sub("", word)) for word in words)
    return " ".join(word for word in stripped if word)
