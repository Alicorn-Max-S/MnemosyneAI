"""Small text helpers."""

import re

from mnemosyne.config import FORGOTTEN_CHAR, FORGOTTEN_SHOWN, TITLE_MAX_CHARS

HEAD_TAIL_MARK = "\n[…]\n"

STRAIGHT_QUOTES = str.maketrans("‘’‚ʼ“”„", "''''\"\"\"")
_OPENING = re.compile(r"^[\"'(\[{«¿¡–—]+")
# A question mark stays: asking is not stating. So do quotes after a digit, which
# are feet and inches, and symbols such as the ones in "C++" and "5%".
_CLOSING = re.compile(r"(?:[.,;:!…)\]}»–—]|(?<![\d\"'])[\"']+)+$")


# A sentence ends at its punctuation and any closing quotes, or at a line break.
_SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*\s+|[。！？]+\s*|\n+\s*")
# Dots that end no sentence: always after these, and after the second group unless
# a new sentence visibly begins. Joining two sentences is harmless, while cutting
# one can part a quote from its "not".
_TITLE = re.compile(r"(?:\b(?:dr|mrs?|ms|prof|st|vs|approx)|\be\.g|\bi\.e)$", re.IGNORECASE)
_MAY_END = re.compile(r"(?:\b(?:etc|jr|sr)|\b[ap]\.m)$", re.IGNORECASE)


def _ends_sentence(text: str, match: re.Match[str]) -> bool:
    """Whether the punctuation found is more than the dot of an abbreviation."""
    if match[0].rstrip(" \t") != ".":
        return True
    before = text[max(0, match.start() - 10):match.start()]
    if _TITLE.search(before):
        return False
    return not (_MAY_END.search(before) and text[match.end():match.end() + 1].islower())


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return the (start, end) of each sentence, with the space that follows it.

    The spans join up and cover the whole text.
    """
    ends = [m.end() for m in _SENTENCE_END.finditer(text) if _ends_sentence(text, m)]
    if text and (not ends or ends[-1] < len(text)):
        ends.append(len(text))
    return list(zip([0, *ends], ends))


def head_and_tail(text: str, max_chars: int) -> list[tuple[int, int]]:
    """Return the span of the whole text, or of its head and tail if it is too long.

    Shown with HEAD_TAIL_MARK between them they are at most `max_chars` long.
    """
    if len(text) <= max_chars:
        return [(0, len(text))]
    half = (max_chars - len(HEAD_TAIL_MARK)) // 2
    head = text.rfind(" ", half // 2, half) + 1 or half
    tail = text.find(" ", len(text) - half, len(text) - half // 2) + 1 or len(text) - half
    return [(0, head), (tail, len(text))]


_FORGOTTEN = re.compile(rf"{FORGOTTEN_CHAR}(?:[{FORGOTTEN_CHAR}\s]*{FORGOTTEN_CHAR})?")


def hide_forgotten(text: str) -> str:
    """Return a text for a model or the user, with "[forgotten]" where words were erased.

    The stored message keeps one mark per character. That says nothing and costs tokens.
    """
    return _FORGOTTEN.sub(FORGOTTEN_SHOWN, text)


def is_forgotten(text: str) -> bool:
    """Whether nothing is left of a text but blanks."""
    return not text.replace(FORGOTTEN_CHAR, " ").strip()


def shorten(text: str, max_chars: int) -> str:
    """Return a text, or its head and tail if it is too long."""
    return HEAD_TAIL_MARK.join(text[a:b] for a, b in head_and_tail(text, max_chars))


def title_line(title: object) -> str | None:
    """Return a conversation's title on one line and not too long, None if there is none."""
    if not isinstance(title, str) or not (line := " ".join(title.split())):
        return None
    return line if len(line) <= TITLE_MAX_CHARS else line[:TITLE_MAX_CHARS - 1].rstrip() + "…"


def any_of(names: list[str]) -> str:
    """Return names as alternatives: "the car, the van or the bike"."""
    return " or ".join(filter(None, (", ".join(names[:-1]), names[-1]))) if names else ""


def wording(text: str) -> str:
    """Reduce a text to its words, so that two notes can be compared word for word.

    Ignores case, spacing, quotation marks and sentence punctuation. Everything
    else can carry meaning and is kept. Returns "" when nothing is left, which
    says nothing about whether two texts are the same.
    """
    words = text.translate(STRAIGHT_QUOTES).casefold().split()
    stripped = (_CLOSING.sub("", _OPENING.sub("", word)) for word in words)
    return " ".join(word for word in stripped if word)
