"""Turns a question into an FTS5 query."""

import re

_WORD = re.compile(r"\w+(?:'\w+)*")
_CONTRACTION = re.compile(r"'(?:s|re|ve|ll|d|m)$")

# Words that say nothing about the topic. "will" and "may" are missing because
# they are also names; BM25 gives a common word little weight anyway.
STOPWORDS = frozenset("""
    a about am an and any are as at be been being but by can could did do does doing
    dont for from had has have having he her hers him his how i if im in into is it
    its ive me mine my of on or our ours she should so than that the their theirs
    them then there these they this those to too us was we were what whats when
    where which who whom whose why with would you your yours
""".split())


def build_fts_query(question: str) -> str:
    """Return an FTS5 query matching notes with any telling word of the question.

    FTS5 reads words separated by spaces as AND, which finds nothing for almost
    any real question. With OR, BM25 ranks by how many words match and how rare
    they are. Returns an empty string when only stopwords are left.
    """
    words: list[str] = []
    for word in _WORD.findall(question.replace("’", "'").lower()):
        if word.endswith("n't"):
            continue
        word = _CONTRACTION.sub("", word)
        if word not in STOPWORDS:
            words.append(word)
    return " OR ".join(f'"{word}"' for word in dict.fromkeys(words))
