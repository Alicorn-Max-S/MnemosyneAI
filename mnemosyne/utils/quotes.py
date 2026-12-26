"""Finds a quote in the text it was taken from, and what it needs around it.

A quote either stands in the text or it does not. There is no similarity here: an
edit that turns "can" into "can't" leaves the text over 90% the same.
"""

import re
import unicodedata

from mnemosyne.config import MESSAGE_CHUNK_CHARS, PASSAGE_MAX_CHARS, RETRACTION_OPENINGS
from mnemosyne.utils.text import STRAIGHT_QUOTES, split_sentences

Span = tuple[int, int]

# ── Matching ────────────────────────────────────────────────────────

# Scripts written without spaces, where any place may be a word boundary.
_UNSPACED = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")


def _normalize(text: str) -> tuple[str, list[int]]:
    """Even out whitespace, case and quote marks, and map each character back."""
    chars: list[str] = []
    places: list[int] = []
    for i, char in enumerate(text):
        if char.isspace():
            if chars and chars[-1] != " ":
                chars.append(" ")
                places.append(i)
            continue
        for folded in char.translate(STRAIGHT_QUOTES).casefold():
            chars.append(folded)
            places.append(i)
    return "".join(chars), places


def _inside_word(text: str, at: int) -> bool:
    """Whether a cut before position `at` would go through a word or a number.

    "can't", "non-smoker", "$1,400", "9:30", "5%" and "-5" are each one piece.
    """
    def char(i: int) -> str:
        return text[i].translate(STRAIGHT_QUOTES) if 0 <= i < len(text) else " "

    before, after = char(at - 1), char(at)
    if unicodedata.combining(after):
        return True
    if before.isalnum() and after.isalnum():
        return not (_UNSPACED.match(before) or _UNSPACED.match(after))
    # The cut is just before or just after a character that may join two parts.
    for left, joint, right in ((before, after, char(at + 1)), (char(at - 2), before, after)):
        if joint in "'-" and left.isalnum() and right.isalnum():
            return True
        if joint in ".,:/–" and left.isdigit() and right.isdigit():
            return True
    if before.isdigit() and after == "%":
        return True
    return before in "-−" and after.isdigit()


def find_quotes(text: str, quote: str) -> list[Span]:
    """Return every place where `quote` stands in `text`, in order.

    Exact but for whitespace, case and quote marks, and only at word boundaries.
    The positions are those in `text`, whose own characters are what to keep.
    """
    wanted = _normalize(quote)[0].rstrip()
    if not wanted:
        return []
    normal, places = _normalize(text)
    found: list[Span] = []
    at = normal.find(wanted)
    while at != -1:
        last = at + len(wanted) - 1
        start, end = places[at], places[last] + 1
        # "ß" becomes "ss": a match may not begin or end between the two.
        whole = (at == 0 or places[at - 1] != start) and (
            last + 1 == len(places) or places[last + 1] != places[last]
        )
        if whole and not _inside_word(text, start) and not _inside_word(text, end):
            found.append((start, end))
        at = normal.find(wanted, at + 1)
    return found


def find_quote(text: str, quote: str) -> Span | None:
    """Return the first place where `quote` stands in `text`, or None."""
    return next(iter(find_quotes(text, quote)), None)


# ── What changes the meaning of a quote ─────────────────────────────

# Negation, condition, hedge, attribution and change of mind. A word too many only
# makes a note longer, and one too few can turn it around.
MARKERS = re.compile(r"""\b(?:
    not | no | nor | never | nobody | none | nothing | nowhere | neither | without | cannot
    | \w+n't | dont | doesnt | didnt | cant | wont | isnt | arent | wasnt | werent | havent
    | hasnt | hadnt | wouldnt | couldnt | shouldnt | aint | hardly | barely | almost | nearly
    | if | unless | whether | except | only | until | till | as\ long\ as | assuming | otherwise
    | might | maybe | perhaps | probably | possibly | could | would | should | (?-i:may)
    | think(?:s|ing)? | thought | guess | suppose[ds]? | supposedly | apparently | allegedly
    | believes? | believed | seems? | seemed | feels?\ like | felt\ like | kind\ of | kinda
    | sort\ of | sorta | unsure | doubts? | wish(?:es)? | hop(?:e|es|ing) | dream(?:s|ed|t|ing)?
    | pretend(?:s|ed|ing)? | imagin(?:e|es|ed|ing) | joked? | joking | kidding | jk | sarcasm | sarcastic
    | says? | said | saying | tells? | told | claims? | claimed | according | heard | reckons?
    | insists? | swears? | asks? | asked | assum(?:e|es|ed) | rumou?rs? | writes | wrote
    | used\ to | anymore | any\ more | no\ longer | stop(?:s|ped|ping)? | quit(?:s|ting)?
    | gave\ up | give\ up | avoid(?:s|ed|ing)? | refus(?:e|es|ed|ing) | was\ going\ to
    | were\ going\ to | actually | nope | nah | wait | oops | instead | formerly | previously
)\b""", re.IGNORECASE | re.VERBOSE)

_FILLER = r"(?:(?:anyways?|well|but|and|so|lol|haha|oh|ok|okay|wait|sorry|hm+|um+|btw)\b\W*)*"
_TAKES_BACK = re.compile(
    r"\W*" + _FILLER + r"(?:%s)" % "|".join(
        re.escape(phrase) + (r"\b" if phrase[-1].isalnum() else "")
        for phrase in RETRACTION_OPENINGS
    )
)
_KIDDING = re.compile(r"\b(?:kidding|joking|jk|sarcasm)\b|^\W*not\W*$")

# Words that tell English from other languages. The weak ones also mean something
# elsewhere ("i" and "to" are Polish), so they only add to the others.
_ENGLISH = frozenset("""
    the and of with that it it's its is you are have has had this but they their she he's
    she's we're they're i'm i've i'd i'll been would can't don't does did didn't like likes
    love loves want wants hate hates go going goes get got gets work works makes make live
    lives moved who what when where because about every after before really very just from
    our your never always was were things there here
""".split())
_ENGLISH_WEAK = frozenset("i a my to we at for he in on so no not me be do can will".split())
_ENGLISH_MIN_SHARE = 0.2


def _looks_english(text: str) -> bool:
    """Whether a sentence is clearly English, so that MARKERS can judge it."""
    words = re.findall(r"\w+(?:'\w+)?", text.translate(STRAIGHT_QUOTES).casefold())
    strong = sum(word in _ENGLISH for word in words)
    weak = sum(word in _ENGLISH_WEAK for word in words)
    return strong > 0 and strong + weak >= _ENGLISH_MIN_SHARE * len(words)


def opens_like_a_correction(text: str) -> bool:
    """Whether a sentence or message starts the way people take something back."""
    return _TAKES_BACK.match(text.translate(STRAIGHT_QUOTES).lower()) is not None


def takes_back(sentence: str) -> bool:
    """Whether a sentence takes back one before it, as "jk" does anywhere in it."""
    return opens_like_a_correction(sentence) or bool(_KIDDING.search(sentence.lower()))


# Words by which people say that something is over, or not as they said before.
_CHANGED = re.compile(r"""\b(?:
    left | leaving | quit(?:s|ting)? | resign(?:ed|ing)? | retired | fired | laid\ off | sold
    | swapped | switch(?:ed|ing)? | traded | replaced | chang(?:e|ed|es|ing) | moved | cancel\w*
    | postponed | delayed | rescheduled | lost | broke | died | dead | gone | ended | over
    | finished | used\ to | no\ longer | any\ ?more | stop(?:ped)? | g[ai]ve(?:n)?\ up | dropped
    | instead | now | nowadays | these\ days | back\ to | not | never | don't | doesn't | isn't
    | aren't | wasn't | didn't | haven't | hasn't | won't | kidding | joking | jk | sorry
    | wrong | mistake | correction | meant
)\b""", re.IGNORECASE | re.VERBOSE)


def says_it_changed(text: str) -> bool:
    """Whether a text says in so many words that something is over or was wrong."""
    plain = text.translate(STRAIGHT_QUOTES)
    return opens_like_a_correction(text) or _CHANGED.search(plain) is not None


# Doubt, and words that are somebody else's: "I think", "my doctor says".
_UNSURE = re.compile(r"""\b(?:
    might | maybe | perhaps | probably | possibly | apparently | supposedly | allegedly
    | unsure | not\ sure | not\ certain | i\ (?:think | guess | suspect | reckon) | according\ to
    | i(?:'ve)?\ heard | (?:told | tells)\ (?:me | us) | (?:was | were | been)\ told
    | (?<=\w\ )(?<!\bi\ )(?<!\bnever\ )(?<!\band\ )(?<!\bbut\ )(?:says | said | claims | claimed | insists | reckons | swears | thinks | believes)
)\b""", re.IGNORECASE | re.VERBOSE)
# The many ways to pass that on in the third person.
_PASSES_ON_DOUBT = re.compile(r"""\b(?:
    might | may | maybe | perhaps | probably | possibly | could | apparently | reportedly
    | supposedly | allegedly | unsure | uncertain | not\ (?:sure | certain) | seems? | likely
    | thinks? | thought | believes? | believed | guess(?:es)? | suspect(?:s|ed)? | reckons? | feels
    | according\ to | heard | told | tells | says? | said | claims? | claimed | insists? | swears?
    | consider(?:s|ing)? | suggest(?:s|ed)? | advised? | recommend(?:s|ed)? | warned
)\b""", re.IGNORECASE | re.VERBOSE)


def sounds_unsure(text: str) -> bool:
    """Whether the user doubts what they say, or passes on what somebody else said."""
    return _UNSURE.search(text.translate(STRAIGHT_QUOTES)) is not None


def passes_on_doubt(statement: str) -> bool:
    """Whether a statement about the user keeps such a doubt, or says whose word it is."""
    return _PASSES_ON_DOUBT.search(statement.translate(STRAIGHT_QUOTES)) is not None


def trim(text: str, start: int, end: int) -> Span:
    """Leave out the whitespace at both ends of a span."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _own_sentences(sentences: list[Span], start: int, end: int) -> tuple[int, int]:
    """Return the numbers of the first and last sentence that a span touches."""
    touched = [n for n, (a, b) in enumerate(sentences) if a < end and start < b]
    return touched[0], touched[-1]


_BULLET = re.compile(r"\s*(?:[-*•–]\s|\d+[.)]\s*)")


def _list_start(text: str, sentences: list[Span], first: int) -> int:
    """Return the number of the line that says what a list is about.

    "- mushrooms" means nothing, or the opposite, without "Things I won't eat:".
    For a sentence that is in no list it is the sentence itself.
    """
    n = first
    while n > 0 and (
        _BULLET.match(text[slice(*sentences[n])])
        or re.fullmatch(r"\s*\d+[.)]\s*", text[slice(*sentences[n - 1])])
    ):
        n -= 1
    if n > 0 and text[slice(*sentences[n - 1])].rstrip().endswith((":", "：")):
        n -= 1
    return n


def after_retraction(text: str) -> str:
    """Return what is left of a text after its last "no, wait", or all of it."""
    for start, end in reversed(split_sentences(text)):
        opening = _TAKES_BACK.match(text[start:end].translate(STRAIGHT_QUOTES).lower())
        if opening is not None:
            return text[start + opening.end():]
    return text


def is_correction(text: str, start: int, end: int) -> bool:
    """Whether a sentence that a span touches opens like a correction."""
    sentences = split_sentences(text)
    first, last = _own_sentences(sentences, start, end)
    return any(opens_like_a_correction(text[a:b]) for a, b in sentences[first:last + 1])


def widen_quote(text: str, start: int, end: int) -> Span:
    """Return a quote's span, or a wider one if the quote alone would mislead.

    An item of a list gets everything from the list's heading on, and
    a sentence that takes something back gets the one before it. Otherwise it
    becomes the whole sentence when the rest of it can change the meaning, when
    it is a question, and when it is not in English, because MARKERS is. The next
    sentences are added for as long as they take something back. Of a sentence that
    never ends, only the part around the quote is taken. A link at either end that the
    quote does not hold is left out: it says nothing and can be longer than the rest.
    """
    sentences = split_sentences(text)
    first, last = _own_sentences(sentences, start, end)
    left, right = sentences[first][0], sentences[last][1]
    rest = f"{text[left:start]} . {text[end:right]}".translate(STRAIGHT_QUOTES)
    is_question = text[left:right].rstrip(" \t\n\"'”’)").endswith(("?", "？"))
    head = _list_start(text, sentences, first)
    # "No wait, the green one" says nothing without what it takes back.
    while (
        head > 0 and opens_like_a_correction(text[slice(*sentences[head])])
        and right - sentences[head - 1][0] <= PASSAGE_MAX_CHARS
    ):
        head -= 1
    needs_before, left = head < first, sentences[head][0]
    is_wide = needs_before or is_question or MARKERS.search(rest) or not _looks_english(text[left:right])
    while last + 1 < len(sentences) and takes_back(text[slice(*sentences[last + 1])]):
        last += 1
        is_wide = True
    if not is_wide:
        return start, end
    left, right = _without_links(text, start, end, left, sentences[last][1])
    return _window(text, start, end, left, right, MESSAGE_CHUNK_CHARS)


# Where a sentence can be cut in two without either part meaning something else.
_JOINT = r"(?:[,;:](?=\s|$)|[(–—]|\s-|\b(?:and|but|or|so|because|then)\b)"
_JOINT_BEFORE = re.compile(rf"{_JOINT}\s*$", re.IGNORECASE)
_JOINT_AFTER = re.compile(rf"\s*{_JOINT}", re.IGNORECASE)
_LETTER = re.compile(r"[^\W\d_]")
# Words that only open a sentence. One that is missing here makes a note a word longer.
_OPENER = re.compile(r"\W*(?:(?:also|and|but|so|oh|ok|okay|well|yes|yeah|fyi|btw|by the way|anyways?)\b\W*)+$", re.IGNORECASE)


def to_joints(text: str, start: int, end: int) -> Span:
    """Return a quote's span, or a wider one where it is cut off inside a clause.

    "I did the backup" is not what "please make sure I did the backup" says. A side is
    left as it is where the sentence has a joint, as before "I work nights" in "I have
    a dog and I work nights". Otherwise the quote gets everything from the start of its
    sentence, and everything up to the next joint. No word is looked for that changes the meaning: there is
    always one more.
    """
    sentences = split_sentences(text)
    first, last = _own_sentences(sentences, start, end)
    left, right = sentences[first][0], sentences[last][1]
    lead = text[left:start]
    if not _LETTER.search(lead) or _JOINT_BEFORE.search(lead) or _OPENER.match(lead):
        left = start
    if _LETTER.search(text, end, right):
        joint = _JOINT_AFTER.search(text, end, right)
        right = joint.start() if joint else right
    elif left == start:
        right = end
    left, right = _without_links(text, start, end, left, right)
    return _window(text, start, end, left, right, MESSAGE_CHUNK_CHARS)


_LINK = r"(?:https?://|www\.)\S+"
_LINK_FIRST = re.compile(rf"\s*(?:\({_LINK}\)|<{_LINK}>|{_LINK})\s+")
_LINK_LAST = re.compile(rf"\s+(?:\({_LINK}\)|<{_LINK}>|{_LINK})[.,;:!?]*\s*$")


def _without_links(text: str, start: int, end: int, left: int, right: int) -> Span:
    """Move the ends of a span inwards past links, as far as the quote in it."""
    while (link := _LINK_FIRST.match(text, left, start)) is not None:
        if _closes_nothing(link[0]):
            break
        left = link.end()
    while (link := _LINK_LAST.search(text, end, right)) is not None:
        if _closes_nothing(link[0]):
            break
        right = link.start()
    return left, right


def _closes_nothing(link: str) -> bool:
    """Whether a link ends with a bracket that opened before it: "(see https://a.b)"."""
    return link.count(")") > link.count("(")


def _word_start(text: str, at: int, limit: int) -> int:
    """Move a cut to the right until it stands before a word, up to `limit`."""
    while 0 < at < limit and not text[at - 1].isspace():
        at += 1
    return at


def _word_end(text: str, at: int, limit: int) -> int:
    """Move a cut to the left until it stands after a word, down to `limit`."""
    while limit < at < len(text) and not text[at].isspace():
        at -= 1
    return at


def _window(text: str, start: int, end: int, left: int, right: int, max_chars: int) -> Span:
    """Return as much of left..right around a quote as fits, cut between words."""
    if right - left > max_chars:
        room = max(max_chars - (end - start), 0)
        before = min(start - left, max(room // 2, room - (right - end)))
        left = _word_start(text, start - before, start)
        right = _word_end(text, min(right, end + room - before), end)
    return trim(text, left, right)


# ── The passage ─────────────────────────────────────────────────────


def passage_around(
    text: str, start: int, end: int, max_chars: int = PASSAGE_MAX_CHARS
) -> Span:
    """Return the span of a quote's sentence with the one before and the one after.

    It reaches further when the quote is taken back later in the text, or when its
    own sentence takes something back. The quote is always whole. What does not
    fit is cut at a word: first what comes before, then what follows.
    """
    sentences = split_sentences(text)
    first, last = _own_sentences(sentences, start, end)
    left, right = sentences[first][0], sentences[last][1]
    if right - left > max_chars:
        return _window(text, start, end, left, right, max_chars)

    if last + 1 < len(sentences):
        reach = next(
            (n for n in range(last + 1, len(sentences))
             if sentences[n][1] - left <= max_chars and takes_back(text[slice(*sentences[n])])),
            last + 1,
        )
        right = _word_end(text, min(sentences[reach][1], left + max_chars), right)
    if first > 0:
        reach = 0 if takes_back(text[left:sentences[first][1]]) else first - 1
        left = _word_start(text, max(sentences[reach][0], right - max_chars), left)
    return trim(text, left, right)
