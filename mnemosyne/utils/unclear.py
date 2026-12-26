"""Words that could mean more than one thing: "It's rusty", said after a car and a bike.

A model names such a word and everything it could mean. Code finds all of that in what
was said, and nobody picks one but the user. Once they have, code fills the answer in.
"""

import re
from collections.abc import Iterable, Mapping

from mnemosyne.config import (
    UNCLEAR_ANSWER_MAX_CHARS,
    UNCLEAR_MEANING_MAX_CHARS,
    UNCLEAR_WORD_MAX_WORDS,
)
from mnemosyne.models import Meaning, UnclearWord
from mnemosyne.utils.clear import ORDINAL, content_words, gender_of, is_pointer
from mnemosyne.utils.quotes import Span, find_quotes
from mnemosyne.utils.text import STRAIGHT_QUOTES, any_of, split_sentences, wording

_ENDING = re.compile(r"'(?:s|re|ve|ll|d|m)$")
_ARTICLE = re.compile(r"^(?:the|an?|my|your|our|his|her|their)\s+", re.IGNORECASE)
# Who they mean is never open, or they mean everything named at once.
_NEVER_OPEN = frozenset("""
    i me my mine myself we us our ours you your yours both all everyone everything who
    the a an
""".split())
# "There must be a board for it" points at no place.
_THERE_IS = re.compile(r"(?:'s|\s+(?:is|are|was|were|must|might|may|will|would|could|should|can|has|have|seems?))\b")
# What stands before or after a word that says what somebody does: "and I connect to it".
_DONE = r"\b(?:to|i|you|we|they|can|could|will|would|cannot|can't|don't|didn't|please)\s+%s\b(?!\s+to)|\b%s\s+to\b"
_PLURAL = frozenset("they them their theirs these those".split())
_GENDERS = {"he": "man", "him": "man", "his": "man", "she": "woman", "her": "woman", "hers": "woman"}
# "It's raining", "it's hard to say": this "it" stands for nothing.
_NO_THING = re.compile(
    r"it(?:'s| is| was|'s been| has been| gets| got)? (?:(?:already|still|so|too|getting|really) )*"
    r"(?:rain|snow|pour|late\b|early\b|dark\b|(?:hard|easy|time|nice|good|great) to\b|\w+day\b)",
    re.IGNORECASE,
)


# ── Where a word stands ─────────────────────────────────────────────


def bare_word(word: str) -> str:
    """Return a word without quotes, capitals or the ending of "it's"."""
    word = " ".join(word.translate(STRAIGHT_QUOTES).casefold().split()).strip("\"'")
    stem = _ENDING.sub("", word)
    return stem if is_pointer(stem) else word


def places_of(text: str, word: str) -> list[Span]:
    """Return every place where a word stands in a text, also the "it" in "it's".

    A "one" in "the other one" is given as the whole phrase. In "the ginger one" or "I
    want one" it is left out: the first says which, and the second means any.
    """
    plain = text.translate(STRAIGHT_QUOTES)
    stem = bare_word(word)
    if not stem:
        return []
    pattern = r"(?<![\w'-])%s(?=$|[^\w'-]|'(?:s|re|ve|ll|d)\b)" % r"\s+".join(map(re.escape, stem.split()))
    found = [m.span() for m in re.finditer(pattern, plain, re.IGNORECASE)]
    phrases = [m.span() for m in ORDINAL.finditer(plain.lower())]
    wide = [
        next((p for p in phrases if p[0] <= start and end <= p[1]), (start, end))
        for start, end in found
        if not _NO_THING.match(plain, start)
    ]
    wide = [
        (start, end) for start, end in wide
        if plain[start:end].casefold() not in ("one", "ones")
    ]
    return list(dict.fromkeys(wide))


def _without_article(text: str) -> str:
    """Return a name without "the", "my" or "a" in front."""
    return wording(_ARTICLE.sub("", text.strip()))


Said = tuple[str, str]  # the ID of a message, and its text or a part of it

# ── What a word could mean ──────────────────────────────────────────


def _find_meaning(name: str, sources: list[Said]) -> Meaning | None:
    """Return a name as it was said, or None if nobody said it."""
    bare = _ARTICLE.sub("", name.strip())
    whose = re.sub(r"^[\w-]+'s\s+", "", bare.translate(STRAIGHT_QUOTES))  # "Tim's tent" for "his tent"
    for words in dict.fromkeys((name, bare, whose)):
        for message_id, text in sources:
            if places := find_quotes(text, words):
                return Meaning(text=text[slice(*places[-1])], message_id=message_id)
    return None


def _is_done(name: str, sources: list[Said]) -> bool:
    """Whether a name is a thing that is done and none that is there: "connect".

    Only for a single plain word, which a noun with an article or a name is not.
    """
    if not re.fullmatch(r"[a-z]+", name):
        return False
    pattern = re.compile(_DONE % (name, name), re.IGNORECASE)
    return any(pattern.search(text.translate(STRAIGHT_QUOTES)) for _, text in sources)


def meanings_of(word: str, names: Iterable[str], sources: list[Said]) -> list[Meaning]:
    """Return the different things a word could mean, each in the words it was said in.

    `sources` are the texts it may come from, each with its message, best first.
    """
    gender = _GENDERS.get(word.casefold())
    found: list[Meaning] = []
    for name in names:
        meaning = _find_meaning(name, sources)
        if (
            meaning is None or not content_words(meaning.text)
            or _is_done(meaning.text, sources)
            or len(meaning.text) > UNCLEAR_MEANING_MAX_CHARS
            or gender and gender_of(meaning.text) not in (gender, None)
        ):
            continue
        words = set(_without_article(meaning.text).split())
        others = [set(_without_article(m.text).split()) for m in found]
        if any(words <= other for other in others):
            continue
        # "the flat", then "the flat in Leith": the same, said more exactly.
        found = [m for m, other in zip(found, others) if not other < words] + [meaning]
    return found


_EXPLAINS = re.compile(r"\b(?:i mean|i meant|meaning|that is|i\.e|talking about)\b", re.IGNORECASE)


def is_told(message: str, start: int, end: int, meanings: list[Meaning]) -> bool:
    """Whether the words around a note say which one is meant: "It's rusty, the bike I mean"."""
    sentences = [s for s in split_sentences(message) if s[1] > start]
    near = message[start:max(end, *(s[1] for s in sentences[:2]))] if sentences else ""
    if not _EXPLAINS.search(near.translate(STRAIGHT_QUOTES)):
        return False
    said = content_words(near)
    return sum(content_words(m.text) <= said for m in meanings) == 1


def read_unclear(
    content: str, points: Mapping[int, Iterable[str]], sources: list[Said], start: int = 0
) -> list[UnclearWord]:
    """Return the words of a note that could mean several of the things named for them.

    The first of `sources` is the note's own message, where the note begins at `start`.
    There only what comes before a word counts.

    `points` holds these names by the place of the word in the note. A word that stands
    there again, and of which nothing else was said, means the same each time.
    """
    found: list[UnclearWord] = []
    spans = {start: end for w in _words_at(content, points) for start, end in places_of(content, w)}
    for place, names in sorted(points.items()):
        if place not in spans:
            continue
        word = content[place:spans[place]]
        stem = word.casefold()
        if stem in _NEVER_OPEN or len(stem.split()) > UNCLEAR_WORD_MAX_WORDS:
            continue
        if stem == "there" and _THERE_IS.match(content.translate(STRAIGHT_QUOTES), spans[place]):
            continue
        message_id, text = sources[0]
        said = [(message_id, text[:start + place]), *sources[1:]]
        meanings = meanings_of(stem, names, said)
        if len(meanings) < 2 or stem in _PLURAL and _are_together(meanings, said):
            continue
        same = {m.text.casefold() for m in meanings}
        twin = next((
            w for w in found
            if w.word.casefold() == stem and {m.text.casefold() for m in w.meanings} == same
        ), None)
        if twin is not None:
            twin.places.append(place)
        else:
            found.append(UnclearWord(word=word, places=[place], meanings=meanings))
    for entry in found:
        if sum(w.word.casefold() == entry.word.casefold() for w in found) == 1:
            entry.places += [
                at for at, _ in places_of(content, entry.word)
                if at not in entry.places and at not in points
            ]
            entry.places.sort()

    # "He lost his keys" asks one question, "he told him" two. "It" and "that one" ask one.
    kept: list[UnclearWord] = []
    for entry in found:
        gender = _GENDERS.get(entry.word.casefold())
        is_echo = (gender is None or _is_possessive(content, entry)) and any(
            _GENDERS.get(e.word.casefold()) == gender and e.word.casefold() != entry.word.casefold()
            and e.meanings == entry.meanings for e in kept
        )
        if not is_echo:
            kept.append(entry)
    return kept


def _words_at(content: str, places: Iterable[int]) -> set[str]:
    """Return the words that stand at some places, with whole phrases such as "the other one"."""
    words = set()
    for place in places:
        phrase = ORDINAL.match(content.lower(), place)
        plain = re.match(r"[\w-]+", content[place:])
        words |= {match[0] for match in (phrase, plain) if match}
    return words


def _are_together(meanings: list[Meaning], sources: list[Said]) -> bool:
    """Whether some things were named in one breath, so that "they" is all of them."""
    text = next((t for _, t in sources if all(find_quotes(t, m.text) for m in meanings)), None)
    if text is None:
        return False
    spans = sorted(find_quotes(text, m.text)[-1] for m in meanings)
    return all(
        re.fullmatch(r"\W*(?:and|&|or)?\W*(?:(?:the|an?|my|our)\s+)?", text[a[1]:b[0]], re.IGNORECASE)
        for a, b in zip(spans, spans[1:])
    )


# ── What hangs on an open word ──────────────────────────────────────

_SUBJECT = r"(?:i|we|you|he|she|it|they|there|this|that|my|our|his|her|their|the|an?)\b"
_CLAUSE_END = re.compile(
    rf"[;:\n]|\s[-–—]\s|,\s+(?=(?:(?:and|but|so|or)\s+)?{_SUBJECT})"
    rf"|\s(?:and|but|so|because|while)\s+(?={_SUBJECT})", re.IGNORECASE,
)


def _clauses(text: str) -> list[Span]:
    """Divide a text where something new is said. "It's rusty and old" stays whole."""
    found = []
    for start, end in split_sentences(text):
        cuts = [m.end() for m in _CLAUSE_END.finditer(text, start, end)]
        found += list(zip([start, *cuts], [*cuts, end]))
    return found


def words_in(content: str, quote: str, words: list[UnclearWord]) -> list[UnclearWord]:
    """Return those of some words, open or settled, that the meaning of a quote hangs on."""
    wide = [
        clause for start, end in find_quotes(content, quote)[:1]
        for clause in _clauses(content) if clause[0] < end and start < clause[1]
    ]
    return [
        w for w in words if any(a <= place < b for place in w.places for a, b in wide)
    ]


_LEAVES_OPEN = re.compile(r"\b(?:or|either|one of|whether)\b", re.IGNORECASE)


def _named(statement: str, word: UnclearWord) -> list[bool]:
    """Return, for each meaning of a word, whether a statement names it."""
    said = content_words(statement)
    sets = [content_words(m.text) for m in word.meanings]
    shared = set.intersection(*sets) if sets else set()
    return [bool((s - shared or s) & said) for s in sets]


def leaves_open(statement: str, word: UnclearWord) -> bool:
    """Whether a statement names all that a word could mean, and says that it is one of them."""
    named = _named(statement, word)
    return bool(named) and all(named) and _LEAVES_OPEN.search(statement) is not None


def decides(statement: str, word: UnclearWord) -> bool:
    """Whether a statement names some of what an open word could mean, but not all.

    It also decides when it names all of them and does not say that it is only one.
    """
    return any(_named(statement, word)) and not leaves_open(statement, word)


# ── Filling an answer in ────────────────────────────────────────────

_REPLACEABLE = frozenset("it he she him them".split())
_POSSESSIVE = frozenset("its his their hers theirs".split())
_VERB = re.compile(
    r"\s*(?:$|[.,;:!?)]|(?:is|was|isn't|wasn't|has|had|hasn't|will|won't|can|can't|could|would|did|didn't"
    r"|does|doesn't|might|should|and|but|or|so)\b)", re.IGNORECASE,
)


def _is_possessive(content: str, word: UnclearWord) -> bool:
    """Whether a word says whose something is."""
    stem = word.word.casefold()
    after = content[word.places[0] + len(word.word):]
    return stem in _POSSESSIVE or stem == "her" and not _VERB.match(after)


def clean_answer(word: UnclearWord | None, answer: str) -> tuple[str, bool]:
    """Return an answer as the user would say it, and whether it is one of the meanings.

    "bike" is taken for "the bike" when no other meaning fits it.

    Raises:
        ValueError: If it is empty, too long, or itself only points at something.
    """
    answer = " ".join(answer.split()).strip(".!\"“”")
    if not answer:
        raise ValueError("The answer is empty: say what the word means, such as 'the bike'")
    if len(answer) > UNCLEAR_ANSWER_MAX_CHARS:
        raise ValueError(
            f"The answer is longer than {UNCLEAR_ANSWER_MAX_CHARS} characters: name only the "
            "person, thing or place the word means"
        )
    answer = re.sub(r"^(?:the user's|your)\s+", "my ", answer, flags=re.IGNORECASE)
    if not content_words(answer) and answer.casefold() not in ("both", "all"):
        raise ValueError(f"{answer!r} does not say what the word means: name the person, thing or place")
    if word is not None:
        wanted = _without_article(answer).split()
        same = [m for m in word.meanings if _without_article(m.text).split() == wanted]
        fits = same or [m for m in word.meanings if set(wanted) <= set(_without_article(m.text).split())]
        if len(fits) == 1:
            return fits[0].text, True
    return answer, False


def _put(content: str, start: int, word: str, answer: str) -> tuple[int, int, str]:
    """Return the span to replace for one place of a word, and what goes there."""
    end = start + len(word)
    rest = content[end:].translate(STRAIGHT_QUOTES)
    ending = re.match(r"'(?:s|re|ve|ll|d)\b", rest)
    ending = ending[0] if ending else ""
    stem = word.casefold()
    name = re.sub(r"^an?\s+", "the ", answer, flags=re.IGNORECASE)
    name = re.sub(r"^your\s+", "my ", name, flags=re.IGNORECASE)
    if word[0].isupper():
        named = name[0].upper() + name[1:]
    else:
        named = re.sub(r"^(?:The|My|Our|His|Her|Their)\b", lambda m: m[0].lower(), name)

    if stem in _POSSESSIVE and not ending:
        return start, end, named + ("'" if named.endswith("s") else "'s")
    if ending == "'ll":
        return start, end + len(ending), f"{named} will"
    may_replace = (
        stem in _REPLACEABLE or " " in stem
        or stem in ("this", "that") and (ending or _VERB.match(rest))
        or stem == "her" and re.match(r"\s*(?:$|[.,;:!?])", rest)
    )
    is_name = answer.casefold() not in ("both", "all")
    if may_replace and is_name and ending in ("", "'s"):
        return start, end, named
    # Where English would break, the word stays and the answer follows it.
    at = end + len(ending)
    aside = re.sub(r"^(?:The|My|Our|His|Her|Their)\b", lambda m: m[0].lower(), name)
    return at, at, f" ({aside})"


def fill_in(content: str, words: list[UnclearWord]) -> str | None:
    """Return a note with what the user settled filled in, or None if nothing is settled.

    Only the settled words change, so that nothing can be added or lost around them.
    """
    changes = [
        _put(content, place, content[place:place + len(w.word)], w.answer)
        for w in words if w.answer is not None for place in w.places
    ]
    if not changes:
        return None
    text = content
    for start, end, new in sorted(changes, reverse=True):
        text = text[:start] + new + text[end:]
    return text


def misreads(content: str, quote: str, words: list[UnclearWord], statement: str) -> str | None:
    """Say how a statement misreads a word of the note it quotes, or None.

    Of an open word it has to name every meaning or none. Of a settled one it must not
    name what the user said it is not.
    """
    for word in words_in(content, quote, words):
        if word.answer is None and decides(statement, word):
            meanings = any_of([m.text for m in word.meanings])
            return f'nobody knows if "{word.shown}" is {meanings}: name them all with "or", or none'
        if names_rejected(statement, [word]):
            return f'the user said that "{word.shown}" is {word.answer} and nothing else'
    return None


def names_rejected(text: str, words: list[UnclearWord]) -> bool:
    """Whether a text names something that a settled word could have meant and does not."""
    said = content_words(text)
    for word in words:
        if word.answer is not None:
            chosen = content_words(word.answer)
            if any((content_words(m.text) - chosen) & said for m in word.meanings):
                return True
    return False
