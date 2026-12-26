"""Checks a clear version of a quote: "I'm saving for a new roof" for "a new one".

A model fills in what the user's words point at. Code cannot tell whether it chose
the right thing, but it can tell when the model did more than fill in. Then the
clear version is dropped. The quote is the evidence either way.
"""

import re

from mnemosyne.utils.quotes import MARKERS, after_retraction, find_quote
from mnemosyne.utils.text import STRAIGHT_QUOTES

# What clear_problem() says when a pronoun has rivals, which rivals_of() names.
A_GUESS = "someone or something else could be meant"
NUMBER_MISSING = "a number is missing"
WORD_MISSING = "a word is missing"

_WORD = re.compile(r"[\w$€£%]+(?:['.,:/-][\w%]+)*")

# Small words that may be added, and that may go: they carry nothing by themselves.
# None of them doubts or sets a condition. Some negate, which has its own check.
_GRAMMAR = frozenset("""
    i i'm i've i'd i'll im ive me my mine myself we we're we've we'd we'll us our ours
    the a an of to in on at for from by with about as and or than that which who whose
    is are was were be been being am has have had having do does did doing done
    there there's it it's its this these those will
    his her their not no
    don't doesn't didn't isn't aren't wasn't weren't haven't hasn't hadn't can't won't
""".split())
# Words that point at something, or only answer. Replacing them is the whole purpose.
_POINTERS = frozenset("""
    it it's its he he's hes him his she she's shes her hers they they're theyre they've them their theirs
    this that that's these those one ones there here then so both same such thing things
    yes yeah yep yup yea correct right exactly sure definitely absolutely indeed ok okay
    please oh well anyway lol haha sorry and but also too you your you're
""".split())
_STANDS_FOR_A_THING = frozenset(
    "it it's its this that that's these those one ones them there such thing things".split()
)
ORDINAL = re.compile(
    r"\b(?:the )?(?:first|second|third|last|other|former|latter)(?: (?:one|option))?\b"
)
# What a pasted text can be called, and how one picks from what was offered.
_PASTED = frozenset({"article", "text", "message", "post", "email"})
_CHOOSING = frozenset({"want", "like", "prefer", "would"})
_CHOICE = re.compile(ORDINAL.pattern + r"|\b(?:one|ones|both|either|please)\b")
_NUMBERS = frozenset("""
    two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen
    sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty
    ninety hundred thousand million half once twice dozen
""".split())
_NEGATIONS = frozenset("""
    not no nor never nobody none nothing nowhere neither without cannot nope nah
""".split())
# A polite wish and no condition.
_WISH = re.compile(r"\bwould like\b")
# "Could you please find me a kayak": how a request begins, and no doubt or condition.
_REQUEST = re.compile(
    r"((?:^|[.!?,;:\n])\W*(?:(?:also|and|but|so|then|now|ok|okay|well|yes|hi|hey|thanks|please)\b\W*)*)"
    r"(?:can|could|would|will) you\b"
)
# Said while changing one's mind, and pointless once the mind is made up.
_TURNS = frozenset({"actually", "wait", "oops", "kidding", "joking", "jk"})


def _words(text: str) -> set[str]:
    """Return the words of a text, with and without a possessive ending."""
    found = _WORD.findall(text.translate(STRAIGHT_QUOTES).casefold())
    return set(found) | {word.removesuffix("'s") for word in found}


def _base(word: str) -> str:
    """Return a word without a regular ending: "seeing" and "sees" are "see"."""
    for ending in ("ing", "ies", "ed", "es", "s", "e", "y"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word.removesuffix(ending)
    return word


def content_words(text: str) -> set[str]:
    """Return the words of a text that name something, in their base form."""
    small = _GRAMMAR | _POINTERS
    return {_base(word.removesuffix("'s")) for word in _words(text) - small} - set(map(_base, small))


def is_pointer(word: str) -> bool:
    """Whether a word only points at something: "it", "there", "that"."""
    return word.casefold() in _POINTERS


def points(text: str) -> bool:
    """Whether a text has a word that may stand for a thing: "it", "that", "one of those"."""
    return not _words(text).isdisjoint(_STANDS_FOR_A_THING)


def numbers(text: str) -> set[str]:
    """Return the numbers of a text, in digits and in words."""
    return {w for w in _words(text) if w in _NUMBERS or any(c.isdigit() for c in w)}


def is_covered(text: str, parts: list[str]) -> bool:
    """Whether some quotes from a text leave nothing of it that means anything.

    "and we" is left of "I live in Berlin and we love it" without its two facts,
    and says nothing.
    """
    spans = [span for part in parts if (span := find_quote(text, part))]
    left = "".join(
        " " if any(start <= i < end for start, end in spans) else char
        for i, char in enumerate(text)
    )
    return bool(spans) and not _words(left) - _GRAMMAR - _POINTERS - _TURNS - {"now", "but"}


def _markers(text: str) -> tuple[int, set[str]]:
    """Return how often a text negates, and its other words that change a meaning."""
    found = [
        " ".join(match[0].split()).replace("'", "")
        for match in MARKERS.finditer(_REQUEST.sub(r"\1", _WISH.sub(
            "like", text.translate(STRAIGHT_QUOTES).casefold()
        )))
    ]
    negations = [w for w in found if w in _NEGATIONS or w.endswith("nt") and w != "want"]
    return len(negations), set(found) - set(negations) - _TURNS


# ── Who "he" or "she" is ────────────────────────────────────────────

_WOMEN = """mother mum mom mama sister aunt auntie daughter wife girlfriend niece grandma
    granny gran nana grandmother stepmother stepmom stepsister stepdaughter godmother
    girl woman lady fiancée bride mrs ms miss""".split()
_MEN = """father dad papa brother uncle son husband boyfriend nephew grandad granddad grandpa
    grandfather stepfather stepdad stepbrother stepson godfather boy man guy fiancé groom
    mr""".split()
_ANYONE = """boss manager colleague coworker teacher doctor dentist therapist nurse lawyer
    neighbour neighbor landlord landlady friend flatmate roommate housemate cousin partner
    ex kid child baby parent sibling trainer coach tenant client student intern twin""".split()
_PERSON = re.compile(
    r"\b(?P<role>(?i:%s))\b\.?(?:'s)?(?:,? (?!(?:Mr|Mrs|Ms|Miss|Dr)\b)(?P<name>[A-Z][\w-]+))?" % "|".join(
        sorted(_WOMEN + _MEN + _ANYONE, key=len, reverse=True)
    )
)
# A capitalized word is taken for a name, unless a place or a date is likely.
_NAME = re.compile(
    r"(?<!\bin )(?<!\bat )(?<!\bto )(?<!\bon )(?<!\bnear )(?<!\bfrom )(?<!\bfor )"
    r"\b[A-Z][a-zà-ÿ]\w*"
)
_NO_NAMES = frozenset("""
    monday tuesday wednesday thursday friday saturday sunday january february march april
    may june july august september october november december he she they his her their we
    you my our your this that these those there here if when while because so then what who
    where why how yes yeah please thanks today yesterday tomorrow every some
""".split()) | _GRAMMAR | _POINTERS | _NEGATIONS | _TURNS
_PRONOUNS = {
    "woman": re.compile(r"\b(?:she|shes|her|hers|herself)\b"),
    "man": re.compile(r"\b(?:he|hes|him|his|himself)\b"),
}


# "a kayak and a tent", "sam, tom and lily", "the Leeds job or the Hull job": a pronoun
# after that can be any of them.
_THE = r"(?:an?|the|my|our|his|her|their)"
_ITEM = rf"(?:{_THE} (?:[\w'-]+ ){{0,2}})?[\w'-]+"
_JOINED = re.compile(rf"(?P<some>(?:{_ITEM}, )*{_ITEM}),? (?:and|or) (?P<last>{_ITEM})")
# Things named for the first time, each in its own sentence or not.
_NEW_THING = re.compile(r"\ban? ((?:[\w'-]+ )?[\w'-]+)")
_IT = re.compile(r"\b(?:it|it's|its|that|this|there(?!'s| is| are| was| were| will| has| have))\b")


def _people(text: str) -> dict[str, str | None]:
    """Return who a text names, each with "woman" or "man" where a word like "aunt" says so."""
    found: dict[str, str | None] = {}
    for match in _PERSON.finditer(text):
        role = match["role"].casefold()
        gender = "woman" if role in _WOMEN else "man" if role in _MEN else None
        name = (match["name"] or "").casefold()
        found[name if name and name not in _NO_NAMES else role] = gender
    for name in _NAME.findall(text):
        name = name.casefold()
        if name not in _NO_NAMES and name not in _WOMEN + _MEN + _ANYONE:
            found.setdefault(name, None)
    return found


def gender_of(name: str) -> str | None:
    """Return "woman" or "man" if the last word for a person in a name says so."""
    roles = [w for w in re.findall(r"\w+", name.casefold()) if w in _WOMEN + _MEN + _ANYONE]
    if not roles or roles[-1] in _ANYONE:
        return None
    return "woman" if roles[-1] in _WOMEN else "man"


def _called(text: str) -> dict[str, str]:
    """Return the people a text names by what they are, each as in "my sister Kay"."""
    found = {}
    for match in _PERSON.finditer(text):
        name = (match["name"] or "").casefold()
        before = re.search(
            r"\b(?:my|our|his|her|their|the|a) (?:\w+ )?$", text[:match.start()], re.IGNORECASE
        )
        start = before.start() if before else match.start()
        is_named = name and name not in _NO_NAMES
        end = match.end() if is_named else match.end("role")
        found[name if is_named else match["role"].casefold()] = text[start:end]
    return found


def _ends_there(name: str, before: str) -> bool:
    """Whether a thing's name surely ends where the pattern stopped, and not a word earlier."""
    return re.search(rf"{re.escape(name)}(?=$|[.,;:!?)]| (?:and|or|in|on|at|for|from|with)\b)", before) is not None


def rivals_of(clear: str, quote: str, sources: list[str]) -> tuple[str, list[str]] | None:
    """Return the pronoun that was replaced although something else could be meant.

    With it come all it could be, or none of them where code cannot tell exactly how
    they are called: "a tent yesterday" is no name.
    """
    said_before = " . ".join(sources).translate(STRAIGHT_QUOTES)
    people = _people(said_before)
    plain = [text.translate(STRAIGHT_QUOTES).casefold() for text in (quote, clear)]
    named = _words(clear)
    open_pronoun = len(_IT.findall(plain[1])) < len(_IT.findall(plain[0]))
    for gender, pronouns in _PRONOUNS.items():
        said, left = (len(pronouns.findall(text)) for text in plain)
        if left >= said:
            continue
        certain = [person for person, known in people.items() if known == gender]
        possible = [person for person, known in people.items() if known in (gender, None)]
        is_settled = len(certain) == 1 and certain[0] in named
        if len(certain) > 1 or len(possible) > 1 and not is_settled:
            called = _called(said_before)
            word = pronouns.search(plain[0])[0]
            return word, [called[p] for p in possible] if set(possible) <= called.keys() else []
        open_pronoun = open_pronoun or not is_settled
    if not open_pronoun:
        return None
    before = said_before.casefold()
    rivals = [
        [*joined["some"].split(", "), joined["last"]] for joined in _JOINED.finditer(before)
    ]
    if len(_IT.findall(plain[1])) < len(_IT.findall(plain[0])):
        rivals.append([m[0] for m in _NEW_THING.finditer(before)])
    added = named - _words(quote) - _GRAMMAR
    for names in rivals:
        words = [_words(name) - _GRAMMAR - _POINTERS for name in names]
        shared = set.intersection(*words) if words else set()
        chosen = [bool((w - shared) & added) for w in words if w - shared]
        if any(chosen) and not all(chosen):
            word = _IT.search(plain[0])
            is_sure = word is not None and len({len(name.split()) for name in names}) == 1 and all(
                _ends_there(name, before) for name in names
            )
            return word[0] if word else "", list(names) if is_sure else []
    return None


def changed_meaning(clear: str, quote: str) -> str | None:
    """Say which number, negation, condition or doubt a clear version adds or loses, or None.

    No reading of the conversation can excuse that. Of a quote that takes something back,
    only what the user settled on has to be kept.
    """
    settled = after_retraction(quote)
    kept = numbers(settled)
    if not kept <= numbers(clear):
        return NUMBER_MISSING
    if (numbers(quote) - kept) & numbers(clear):
        return "a number that was taken back"

    negated, changed = _markers(clear)
    least, must_keep = _markers(settled)
    most, may_keep = _markers(quote)
    if not _words(settled):  # the answer was just "no"
        least = most
    if not least <= negated <= most:
        return "a negation was added or lost"
    if not must_keep <= changed <= may_keep:
        return "a condition or doubt was added or lost"
    return None


def clear_problem(
    clear: str, quote: str, sources: list[str], before: list[str] | None = None
) -> str | None:
    """Say why a clear version may say something else than the quote, or None.

    `sources` are the texts its words may come from, and `before` what was said up
    to the end of the quote, where the people it speaks of have been named. Of a
    quote that takes something back, only what the user settled on has to be kept.
    """
    settled = after_retraction(quote)
    if quote.rstrip().endswith("?") != clear.rstrip().endswith("?"):
        return "a question became a statement, or the other way round"

    # Another form of a word that is there is no new word. The user's own words have
    # to keep theirs, which is checked last.
    added = _PASTED
    if _CHOICE.search(quote.casefold()):
        added = added | _CHOOSING
    known = set(map(_base, _GRAMMAR.union(added, _words(quote), *map(_words, sources))))
    if {w for w in _words(clear) if not {_base(w), _base(w.removesuffix("'s"))} & known}:
        return "a new word"

    problem = changed_meaning(clear, quote)
    if problem is not None:
        return problem

    pointless = _GRAMMAR | _POINTERS | _TURNS | _NEGATIONS
    said = _words(ORDINAL.sub(" ", settled.translate(STRAIGHT_QUOTES).casefold()))
    if {w for w in said - pointless if w.removesuffix("'s") not in _words(clear)}:
        return WORD_MISSING
    if rivals_of(clear, quote, sources if before is None else before):
        return A_GUESS
    return None
