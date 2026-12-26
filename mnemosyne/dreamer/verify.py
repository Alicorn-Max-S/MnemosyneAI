"""Checks the evidence behind everything the Dreamer writes.

A genuine quote does not prove a conclusion, and a model that judges conclusions lets
many wrong ones through. So both are needed: code finds the quotes, here, and a second
call judges what follows from them, which accept() reads.
"""

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from mnemosyne.config import (
    LIMIT_KINDS,
    LIMIT_KINDS_THAT_HURT,
    NOTE_TYPE_INFERENCE,
    PATTERN_MIN_OCCASIONS,
    PROFILE_LIMIT_SECTIONS,
    PROFILE_SECTIONS,
    SECTION_LIMITS,
    SECTION_LIMITS_OF_OTHERS,
    STATEMENT_FACT,
    STATEMENT_MAX_CHARS,
    STATEMENT_PATTERN,
    STATEMENT_QUOTE_MIN_WORDS,
    STATEMENT_RULE,
    TRUST_USER,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import Evidence, Note
from mnemosyne.retrieval.render import add_sources, unscored
from mnemosyne.utils.clear import content_words, numbers, points
from mnemosyne.utils.dates import event_in_words
from mnemosyne.utils.quotes import (
    find_quote,
    find_quotes,
    passes_on_doubt,
    sounds_unsure,
    trim,
    widen_quote,
)
from mnemosyne.utils.text import wording
from mnemosyne.utils.unclear import misreads

logger = logging.getLogger(__name__)

STATEMENT_KINDS = (STATEMENT_FACT, STATEMENT_RULE, STATEMENT_PATTERN)
VERDICT_SUPPORTED = "supported"
NOT_MEANT = "it was not meant seriously"
IS_OVER = "it is over"
ONE_MOMENT = "it tells how things stood at one moment"
NO_DATE = "it speaks of now, which will be long ago: say when, or leave it out"
UNNAMED = "it points at something without saying what"
USER_CORRECTED = "the user corrected this"


@dataclass
class Claim:
    """What a model says about the user, until it is stored or refused."""

    kind: str
    content: str
    about: str = "user"
    when: str | None = None
    section: str | None = None
    limit: str | None = None      # one of LIMIT_KINDS, by the first model's word
    keywords: list[str] = field(default_factory=list)
    cited: list[tuple[str, str]] = field(default_factory=list)  # note ID, quote
    disputed_by: str | None = None
    replaces: Note | None = None  # an older statement that this one makes wider
    adds_to: Note | None = None   # an existing statement that this only confirms
    evidence: list[Evidence] = field(default_factory=list)  # what stood up to the checks
    refused: str | None = None    # why it is not stored
    # What the second call may name as the same: existing statements and earlier claims.
    similar: "dict[str, Note | Claim]" = field(default_factory=dict)
    stored: Note | None = None    # the statement it became, or was added to


# ── The words of a note that may be cited ───────────────────────────


def _words(text: str) -> int:
    """Return the number of words of a text."""
    return len(wording(text).split())


def evidence_quote(content: str, quote: str, gone: list[str]) -> str | None:
    """Return the exact words of a note that a quote may stand for, or None.

    `gone` holds words of the note that a later one replaced. Of a quote that runs into
    them the longest part outside is taken. Otherwise it is widened by the "not" or
    "if" around it.
    """
    span = find_quote(content, quote)
    if span is None:
        return None
    start, end = span
    cuts = sorted(place for words in gone for place in find_quotes(content, words))
    if any(left < end and start < right for left, right in cuts):
        pieces, at = [], start
        for left, right in cuts:
            pieces.append((at, min(left, end)))
            at = max(at, right)
        pieces.append((at, end))
        start, end = max(
            (trim(content, a, b) for a, b in pieces if a < b),
            key=lambda piece: piece[1] - piece[0], default=(start, start),
        )
    else:
        wide = widen_quote(content, start, end)
        if not any(left < wide[1] and wide[0] < right for left, right in cuts):
            start, end = wide
    kept = content[start:end]
    if _words(kept) < min(STATEMENT_QUOTE_MIN_WORDS, max(_words(content), 1)):
        return None
    return kept


def words_gone(note: Note, parts: list[str | None]) -> list[str] | None:
    """Return the words of a note that no longer hold, or None if that is unclear.

    The words can be from a merged copy that puts the same thing another way.
    """
    if any(part is None or find_quote(note.content, part) is None for part in parts):
        return None
    return [part for part in parts if part is not None]


# ── Checks that need no model ───────────────────────────────────────

_CLAUSES = re.compile(r"\w\W+(?:and|but|so|because|since)\b|\w[,;:.!?]\s", re.IGNORECASE)
_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")
_FAMILY = r"""mother|mum|mom|father|dad|parents?|sisters?|brothers?|siblings?|aunt|uncle|cousins?
    |niece|nephew|grandma|granny|gran|nana|grandmother|grandad|granddad|grandpa|grandfather
    |sons?|daughters?|child|children|kids?|baby|toddler|twins?|step\w+|wife|husband|partner
    |girlfriend|boyfriend|fianc[eé]e?|friends?|flatmates?|roommates?|housemates?|neighbou?rs?
    |colleagues?|dogs?|cats?|pupp(?:y|ies)|kittens?|horse|rabbits?|hamster|parrot|pets?"""
_OF_OTHERS = re.compile(
    rf"\s*(?:one\ of\ )?the\ user's\ (?:[\w-]+\ ){{0,2}}(?:{_FAMILY})\b(?!')",
    re.IGNORECASE | re.VERBOSE,
)
# "the user's flatmate Jo", "Jo, the user's flatmate" is left to the model.
_INTRODUCED = re.compile(rf"(?i:the\ user's\ (?:[\w-]+\ ){{0,2}})((?i:{_FAMILY}))\ ([A-Z][\w-]+)", re.VERBOSE)
# "the user's mum thinks the user should ..." is about the user after all.
_SAYS_OF_USER = re.compile(
    rf"\s*the\ user's\ (?:[\w-]+\ ){{0,2}}(?:{_FAMILY})\ (?:\w+\ )?"
    r"(?:thinks|says|said|believes|told|tells|wants|worries|suspects)\b.*\bthe\ user\b",
    re.IGNORECASE | re.VERBOSE,
)
_NOW = re.compile(
    r"\b(?:currently|right now|at the moment|at present|presently|so far|for now|as of now"
    r"|is (?:asking|trying|wondering|testing|looking into))\b", re.IGNORECASE,
)
_YEAR = re.compile(r"\b(?:19|20)\d\d\b")
_POINTS = re.compile(
    r"\bsuch an? (?:act|action|approach|case|decision|idea|situation|step|thing|way)\b"
    r"|\bdoing (?:so|this|that)\b", re.IGNORECASE,
)
_OF_USER = re.compile(r"\s*(?:the|this) user\b(?!')", re.IGNORECASE)


def _says_who(text: str, who: str, name: str) -> bool:
    """Whether a text holds both a name and what that person is to the user."""
    words = set(re.findall(r"\w+", text))
    return name in words and who in words


def _digits(text: str) -> set[str]:
    """Return the numbers written in digits: "1,400" is "1400" and "04" is "4". 3D is none."""
    return {
        re.sub(r"[.,](?=\d{3}(?:\D|$))", "", found).lstrip("0") or "0"
        for found in _DIGITS.findall(re.sub(r"\b[23]d\b", "", text, flags=re.IGNORECASE))
    }


def is_user(about: str) -> bool:
    """Whether a model's word for who something is about means the user."""
    return about.strip().lower() in ("user", "the user")


def includes_user(about: str) -> bool:
    """Whether it means the user, perhaps with others: "user and brother"."""
    return re.search(r"\buser\b(?!')", about, re.IGNORECASE) is not None


def form_problem(claim: Claim) -> str | None:
    """Say what is wrong with a statement whatever its evidence, or None."""
    if claim.kind not in STATEMENT_KINDS:
        return "an unknown kind"
    if not claim.content or len(claim.content) > STATEMENT_MAX_CHARS:
        return "empty or too long"
    if is_user(claim.about) and claim.adds_to is None and "user" not in claim.content.lower():
        return "it does not say that it is about the user"
    if claim.adds_to is None:
        if _POINTS.search(claim.content):
            return UNNAMED
        if (
            claim.limit not in LIMIT_KINDS_THAT_HURT
            and _NOW.search(claim.content) and not _YEAR.search(claim.content)
        ):
            return NO_DATE
    return None


class EvidenceChecker:
    """Finds what a claim cites in the store, and drops what does not stand."""

    def __init__(self, db: SQLiteStore) -> None:
        """Initialize with the store."""
        self._db = db

    async def check(self, claim: Claim, peer_id: str, offered: Mapping[str, Note]) -> None:
        """Fill in a claim's evidence, or say in `refused` why it cannot be stored.

        `offered` holds the notes of the request by ID. Each is read again, because
        it may have been corrected since.
        """
        claim.refused = form_problem(claim)
        if claim.refused:
            return
        problems = []
        misread: dict[str, str] = {}  # by message, what the statement gets wrong
        evidence: dict[str, Evidence] = {}
        claim.cited = [(_home_of(i, quote, offered), quote) for i, quote in claim.cited]
        fresh = await self._db.get_notes_by_ids([i for i, _ in claim.cited if i in offered])
        replaced = await self._db.get_replacements(list(fresh))
        for note_id, quote in claim.cited:
            note = fresh.get(note_id)
            problem = _note_problem(note, peer_id)
            if problem is None and note.reading != offered[note_id].reading:
                problem = "a note that the user settled meanwhile"
            if problem is None:
                parts = [p.quote for p in replaced[note_id].parts] if note_id in replaced else []
                whole = note_id in replaced and replaced[note_id].is_whole
                gone = None if whole else words_gone(note, parts)
                kept = None if gone is None else evidence_quote(note.content, quote, gone)
                if gone is None:
                    problem = "a note that was replaced"
                elif kept is None:
                    problem = "a quote that is not in the note, too short or replaced"
                elif problem := misreads(note.content, quote, note.unclear, claim.content):
                    misread[note.source_message_id or note_id] = problem
            if problem is not None:
                problems.append(problem)
                continue
            if note_id not in evidence or len(kept) > len(evidence[note_id].quote):
                evidence[note_id] = Evidence(
                    note=note, quote=kept,
                    disputed_by=await self._disputed(note, claim.disputed_by),
                )
        claim.evidence = list(evidence.values())
        # "I kept the bike" does not save "The user's bike is rusty" from the open "it".
        if misread and all((e.note.source_message_id or e.note.id) in misread for e in claim.evidence):
            claim.refused = next(iter(misread.values()))
            return
        if not claim.evidence:
            claim.refused = f"no evidence left: {', '.join(dict.fromkeys(problems)) or 'none cited'}"
            return
        await self._widen(claim)
        await self._introduce(claim, peer_id)
        await self._name(claim)
        claim.refused = await self._problem(claim)

    async def _widen(self, claim: Claim) -> None:
        """Add what an older statement rests on to one that says more, or often."""
        known = claim.replaces or (
            claim.adds_to if claim.kind == STATEMENT_PATTERN else None
        )
        if known is not None:
            have = {e.note.id for e in claim.evidence}
            older = (await self._db.get_evidence([known.id])).get(known.id, [])
            claim.evidence += [
                e for e in older if e.note.id not in have
                and not misreads(e.note.content, e.quote, e.note.unclear, claim.content)
            ]

    async def _introduce(self, claim: Claim, peer_id: str) -> None:
        """Add the user's words that say who somebody in the statement is.

        "The user's flatmate Jo can't have milk" needs "jo is my flatmate" as well, which a
        model forgets, and then the second call has to refuse a limit. The words have to
        hold both the name and what the person is. Whether they mean that, it judges.
        """
        people = {(who.casefold(), name) for who, name in _INTRODUCED.findall(claim.content)}
        said = [e.note.content.casefold() for e in claim.evidence]
        missing = [
            (who, name.casefold()) for who, name in people
            if not any(_says_who(text, who, name.casefold()) for text in said)
        ]
        if not missing:
            return
        notes = [
            n for n in await self._db.get_canonical_notes(peer_id) if n.trust == TRUST_USER
        ]
        for who, name in missing:
            found = [n for n in notes if _says_who(n.content.casefold(), who, name)]
            replaced = await self._db.get_replacements([n.id for n in found])
            found = [n for n in found if n.id not in replaced]
            if found:
                note = min(found, key=lambda n: len(n.content))  # the plainest one
                claim.evidence.append(Evidence(note=note, quote=note.content))

    async def _name(self, claim: Claim) -> None:
        """Add the note that says what a quote only points at.

        "I can't get into one of those" gives "The user can't get into a cable car" only
        with "they all went up in the cable car", said earlier in the same message. A model
        reads that and forgets to cite it. Whether the words belong together, the second
        call judges. Nothing is added where nobody knows what is meant.
        """
        pointing = [
            e.note for e in claim.evidence
            if e.note.source_message_id and points(e.quote) and not e.note.unclear
        ]
        if not pointing:
            return
        shown = [text for e in claim.evidence for text in (e.quote, e.note.search_text)]
        for result in await add_sources(self._db, [unscored(e.note) for e in claim.evidence]):
            shown += [text for text in (result.passage, result.note.context_quote) if text]
        missing = content_words(claim.content) - content_words(" ".join(shown)) - {"user"}
        if not missing:
            return
        have = {e.note.id for e in claim.evidence}
        others = [
            n for message_id in dict.fromkeys(n.source_message_id for n in pointing)
            for n in await self._db.get_notes_from_message(message_id)
            if n.id not in have and not n.is_invalidated and n.canonical_note_id is None
            and n.trust == TRUST_USER and n.note_type != NOTE_TYPE_INFERENCE and not n.unclear
        ]
        replaced = await self._db.get_replacements([n.id for n in others])
        others = [n for n in others if n.id not in replaced]
        while others:
            # The one that names most of it, and of those the plainest.
            best = max(others, key=lambda n: (len(missing & content_words(n.content)), -len(n.content)))
            named = missing & content_words(best.content)
            if not named:
                return
            claim.evidence.append(Evidence(note=best, quote=best.content))
            missing -= named
            others.remove(best)

    async def _disputed(self, note: Note, quote: str | None) -> str | None:
        """Return the assistant's own words against a note, if it said them."""
        if not quote or note.source_message_id is None:
            return None
        reply = await self._db.get_reply(await self._db.get_message(note.source_message_id))
        span = find_quote(reply.content, quote) if reply else None
        return reply.content[slice(*span)] if span else None

    async def _problem(self, claim: Claim) -> str | None:
        """Say why the evidence that is left cannot carry the statement, or None."""
        if claim.kind == STATEMENT_PATTERN:
            occasions = await self._db.count_occasions(
                [e.note.canonical_note_id or e.note.id for e in claim.evidence]
            )
            if occasions < PATTERN_MIN_OCCASIONS:
                return "a pattern from one occasion"
        # With several clauses the doubt may be about another one: the second call decides.
        if all(
            sounds_unsure(e.quote) and not _CLAUSES.search(e.quote) for e in claim.evidence
        ) and not passes_on_doubt(claim.content):
            return "a doubt or somebody else's word became a certainty"
        if await self._has_unknown_number(claim):
            return "a number that is not in the evidence"
        return None

    async def _has_unknown_number(self, claim: Claim) -> bool:
        """Whether a statement names a number that nothing around its quotes does.

        "On Monday" may become its date. A number the user wrote in words cannot be
        compared, which leaves it to the second call.
        """
        results = await add_sources(self._db, [unscored(e.note) for e in claim.evidence])
        texts = [
            text for r in results for text in (
                r.note.content, r.note.clear_text, r.note.context_quote, r.passage, r.said_on,
                r.note.event_start and event_in_words(r.note.event_start, r.note.event_end),
                r.note.event_start, r.note.event_end,
            ) if text
        ]
        known = set().union(*map(_digits, texts))
        # "Next summer" is a year too, near the one in which it was said.
        known |= {str(int(r.said_on[:4]) + n) for r in results for n in (-1, 0, 1)}
        in_words = any(not any(c.isdigit() for c in n) for t in texts for n in numbers(t))
        return not in_words and not _digits(claim.content) <= known


def _home_of(note_id: str, quote: str, offered: Mapping[str, Note]) -> str:
    """Return the note of the request that a quote is from.

    The notes of one message stand in each other's passages, so a model often copies the
    right words and names the note next to them. They are the user's exact words either
    way. Words that no note of the request holds stay where they were cited, and fail.
    """
    cited = offered.get(note_id)
    if (
        cited is None or find_quote(cited.content, quote) is not None
        or _words(quote) < STATEMENT_QUOTE_MIN_WORDS
    ):
        return note_id
    found = [n for n in offered.values() if find_quote(n.content, quote) is not None]
    found.sort(key=lambda n: n.source_message_id != cited.source_message_id)
    return found[0].id if found else note_id


def _note_problem(note: Note | None, peer_id: str) -> str | None:
    """Say why a note cannot be evidence at all, or None."""
    if note is None or note.peer_id != peer_id:
        return "a note that was not in the request"
    if note.is_invalidated:
        return "a note that was corrected"
    if note.note_type == NOTE_TYPE_INFERENCE:
        return "a statement as evidence"
    if note.trust != TRUST_USER:
        return "a note that the user did not write"
    return None


# ── The second call ─────────────────────────────────────────────────


def read_verdicts(reply: object) -> dict[int, dict] | None:
    """Return a reply's verdicts by number, or None if it is no answer at all."""
    entries = reply.get("verdicts") if isinstance(reply, dict) else None
    if not isinstance(entries, list):
        return None
    found: dict[int, dict] = {}
    for entry in entries:
        if isinstance(entry, dict) and isinstance(entry.get("verdict"), str):
            try:
                found.setdefault(int(entry["n"]), entry)
            except (KeyError, TypeError, ValueError):
                logger.debug("Ignoring a verdict without a number")
    return found or None


def may_try_again(claim: Claim) -> bool:
    """Whether a refused claim is worth one more try, with the reason in hand.

    Many that are refused say a word too much, and what is true in them would be lost.
    With a limit nothing but the user's own correction is final. What was so for a moment
    is not worth it, nor is one quote that has no place on the card.
    """
    if claim.adds_to is not None or claim.refused == USER_CORRECTED:
        return False
    if claim.limit is not None or claim.refused == NO_DATE:
        return True
    if claim.refused in (NOT_MEANT, IS_OVER, ONE_MOMENT):
        return False
    return claim.section is not None or len(claim.cited) > 1


def accept(claim: Claim, verdict: dict) -> str | None:
    """Say why the second call does not let a claim through, or None.

    A model can call something supported right after naming what is wrong with it. Every
    part of its answer has to agree.
    """
    adds = verdict.get("adds")
    if isinstance(adds, str) and adds.strip().lower() not in ("", "null", "none", "nothing"):
        return f"it says more than the quotes: {adds.strip()}"
    if verdict.get("meant") is not True:
        return NOT_MEANT
    if verdict.get("over") is not False:
        return IS_OVER
    if verdict.get("clear") is False:
        return UNNAMED
    if verdict.get("lasts") is False and limit_kind(claim, verdict) not in LIMIT_KINDS_THAT_HURT:
        return ONE_MOMENT
    if verdict["verdict"] != VERDICT_SUPPORTED:
        return "it does not follow from the quotes"
    if not includes_user(str(verdict.get("about"))) and _OF_USER.match(claim.content):
        return "it is about somebody else"
    return None


def limit_kind(claim: Claim, verdict: dict) -> str | None:
    """Return what kind of limit a claim is, or None.

    The second call decides, because it has to say first what would go wrong. The first
    model alone can only add what may hurt somebody.
    """
    kind = verdict.get("limit")
    if kind not in LIMIT_KINDS:
        kind = claim.limit if claim.limit in LIMIT_KINDS_THAT_HURT else None
    if claim.kind == STATEMENT_PATTERN and kind not in LIMIT_KINDS_THAT_HURT:
        return None  # "tends to spend little" is no budget
    return kind


def card_section(claim: Claim, verdict: dict) -> str | None:
    """Return the place of an accepted claim on the Peer Card, or None.

    A limit is the user's own only if both models say so, each without knowing what the
    other said, and the statement does not begin with somebody else.
    """
    is_limit = limit_kind(claim, verdict) is not None
    if not is_limit and (
        claim.kind == STATEMENT_PATTERN or claim.section not in PROFILE_SECTIONS
        or claim.section in PROFILE_LIMIT_SECTIONS
    ):
        return None
    is_own = (
        includes_user(claim.about) and includes_user(str(verdict.get("about")))
        and (not _OF_OTHERS.match(claim.content) or _SAYS_OF_USER.match(claim.content))
    )
    if is_limit:
        return SECTION_LIMITS if is_own else SECTION_LIMITS_OF_OTHERS
    return claim.section if is_own else "relationships"
