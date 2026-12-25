"""Small text helpers."""

import re

_STRAIGHT_QUOTES = str.maketrans("‘’‚ʼ“”„", "''''\"\"\"")
_OPENING = re.compile(r"^[\"'(\[{«¿¡–—]+")
# A question mark stays: asking is not stating. So do quotes after a digit, which
# are feet and inches, and symbols such as the ones in "C++" and "5%".
_CLOSING = re.compile(r"(?:[.,;:!…)\]}»–—]|(?<![\d\"'])[\"']+)+$")


# A sentence ends at its punctuation and any closing quotes, or at a line break.
_SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*\s+|[。！？]+\s*|\n+\s*")


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return the (start, end) of each sentence, with the space that follows it.

    The spans join up and cover the whole text.
    """
    ends = [match.end() for match in _SENTENCE_END.finditer(text)]
    if text and (not ends or ends[-1] < len(text)):
        ends.append(len(text))
    return list(zip([0, *ends], ends))


def find_exact(text: str, quote: str) -> tuple[int, int] | None:
    """Return where `quote` stands in `text`, character for character, or None.

    It must begin and end at word boundaries: "ham" is not in "Birmingham".
    """
    if not quote:
        return None
    start = text.find(quote)
    while start != -1:
        end = start + len(quote)
        cuts_word = (
            (start > 0 and text[start - 1].isalnum() and quote[0].isalnum())
            or (end < len(text) and text[end].isalnum() and quote[-1].isalnum())
        )
        if not cuts_word:
            return start, end
        start = text.find(quote, start + 1)
    return None


def wording(text: str) -> str:
    """Reduce a text to its words, so that two notes can be compared word for word.

    Ignores case, spacing, quotation marks and sentence punctuation. Everything
    else can carry meaning and is kept. Returns "" when nothing is left, which
    says nothing about whether two texts are the same.
    """
    words = text.translate(_STRAIGHT_QUOTES).casefold().split()
    stripped = (_CLOSING.sub("", _OPENING.sub("", word)) for word in words)
    return " ".join(word for word in stripped if word)
