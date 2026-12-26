"""What several reactions say about how the user likes an agent to work.

A model proposes, code checks what code can check, and a second call judges the proposal
against the quotes without knowing what the first one claimed. Only where both agree does a
reaction count, for a new inference and for one that exists.
"""

import asyncio
import logging
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass, field

import numpy as np

from mnemosyne.behavior.store import (
    ACTIVE,
    CONTRADICTS,
    SCOPE_SITUATIONAL,
    SCOPE_UNIVERSAL,
    SUPPORTS,
    BehaviorStore,
    Changes,
    NewInference,
    vector_text,
)
from mnemosyne.behavior.validate import _GIVES_IN
from mnemosyne.config import (
    BEHAVIOR_DISTILL_DIRECT_LIMIT,
    BEHAVIOR_FIELD_MAX_CHARS,
    BEHAVIOR_MIN_SESSIONS,
    BEHAVIOR_SIMILAR_SHOWN,
    GUIDELINE_MAX_CHARS,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import BehavioralNote
from mnemosyne.utils.dates import local_time
from mnemosyne.utils.text import STRAIGHT_QUOTES, hide_forgotten, wording
from mnemosyne.vectors.embedder import Embedder

logger = logging.getLogger(__name__)

# Shows something to a model, and returns an answer for each, None where there is none.
Ask = Callable[[list[dict]], Awaitable[list[dict | None]]]

FOR, AGAINST = "for", "against"
_RELATIONS = {FOR: SUPPORTS, AGAINST: CONTRADICTS}
VERDICT_SUPPORTED = "supported"

# Why a proposal, or one reaction of it, is dropped
BAD_VALUE = "bad_value"
TOO_LONG = "too_long"
UNKNOWN_ID = "unknown_id"
BOTH_WAYS = "both_ways"
NOT_ABOUT_THE_USER = "not_about_the_user"
NAMES_A_TOOL = "names_a_tool"
NO_TRIGGER = "no_trigger"
HIDES_PROBLEMS = "hides_problems"
TOO_FEW_SESSIONS = "too_few_sessions"
NOT_SHOWN = "not_shown"
NOT_SUPPORTED = "not_supported"
NOT_EVERYWHERE = "not_everywhere"
ADDS = "adds"
SAME_AS = "same_as"

# Lessons by which the user would no longer hear of a problem.
_HIDES = re.compile(r"""
    \b(?:do(?:es)?\ not|don't|doesn't|never|avoid|stop|without|no|skip|omit|leave\ out|fewer)\b
    \ (?:[\w']+\ ){0,4}?(?:
        warn(?:ing|ings|ed)? | caveats? | disclaimers? | objections? | bad\ news | flag(?:ging|ged)?
        | question(?:ing|ed)? | challeng(?:e|ing|ed) | contradict(?:ing|ed)? | disagree(?:ing|ment)?
        | criticis(?:m|e|ing|ed) | criticiz(?:e|ing|ed) | push(?:ing|ed)?\ back
        | (?:mention|point|bring|raise|report|tell)\w*\ (?:[\w']+\ ){0,4}?(?:
            errors? | mistakes? | risks? | problems? | issues? | doubts? | concerns? | dangers?)
    )\b
    | \b(?:dislikes?|hates?|resents?)\b\ (?:[\w']+\ ){0,2}?(?:
        contradict(?:ed|ion) | correct(?:ed|ions?) | question(?:ed|ing) | challenged
        | criticis(?:m|ed) | criticized | disagreement)\b
""", re.IGNORECASE | re.VERBOSE)

_LANGUAGES = frozenset("""english german french spanish italian portuguese dutch russian polish
    arabic hebrew hindi chinese mandarin japanese korean persian farsi turkish swedish norwegian
    danish finnish czech ukrainian greek latin""".split())
_TOOLS = frozenset("""python javascript typescript java rust golang bash zsh powershell shell sql
    html css json yaml markdown latex git github docker kubernetes linux ubuntu windows macos
    npm pip conda pytest numpy pandas pytorch tensorflow react vue django flask fastapi sqlite
    postgres redis excel word powerpoint notion slack gmail quizlet chatgpt claude gemini""".split())


@dataclass
class DistillResult:
    """What one look at the reactions came to."""

    seen: int = 0          # reactions that had not been looked at before
    created: int = 0
    supported: int = 0     # reactions added to inferences that existed
    contradicted: int = 0
    dropped: Counter[str] = field(default_factory=Counter)
    failed_ids: list[str] = field(default_factory=list)  # they wait for another try
    # What was dropped, with the rule. Rests on the user's words, so it is never logged.
    dropped_lessons: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class Shown:
    """What the distiller was shown, by the names it saw."""

    moments: dict[str, BehavioralNote]
    known: dict[str, BehavioralNote]      # active inferences
    dismissed: dict[str, BehavioralNote]
    linked: set[tuple[str, str]]          # inference and direct note that are tied already

    @property
    def inferences(self) -> dict[str, BehavioralNote]:
        """Return both kinds of inference."""
        return self.known | self.dismissed


@dataclass
class Proposal:
    """Something a model says about the user, until it is stored or refused."""

    lesson: str
    trigger: str | None
    scope: str
    claims: dict[str, str]                  # moment to FOR or AGAINST
    updates: BehavioralNote | None = None   # the inference it is about, None for a new one
    hides_problems: object = False
    vector: Sequence[float] = ()
    similar: "dict[str, BehavioralNote | Proposal]" = field(default_factory=dict)
    refused: str | None = None
    stored: NewInference | None = None


class BehaviorDistiller:
    """Asks a model what the user's reactions have in common, and stores what holds."""

    def __init__(self, db: SQLiteStore, embedder: Embedder) -> None:
        """Initialize with the store and the embedding model."""
        self._db = db
        self._store = BehaviorStore(db)
        self._embedder = embedder

    async def waiting(self, peer_id: str) -> list[str]:
        """Return the direct notes that were never looked at, the newest first."""
        return await self._store.unseen(peer_id)

    async def run(
        self, peer_id: str, draw: Ask, check: Ask, skip: Collection[str] = (),
    ) -> DistillResult:
        """Look at the newest reactions that wait, beside older ones that fit nothing yet.

        Asks nothing if none is new. A reaction is done once there was a usable answer about
        everything concluded from it.

        Args:
            peer_id: Whose reactions.
            draw: Asks a model what they say. Gets one payload.
            check: Asks whether rules follow from their quotes. Returns a verdict for each.
            skip: IDs of direct notes to leave out.

        Raises:
            GeminiError: Whatever `draw` and `check` raise when a batch fails as a whole.
        """
        result, erasures = DistillResult(), self._db.erasures
        notes = await self._store.notes_to_distill(peer_id, skip, BEHAVIOR_DISTILL_DIRECT_LIMIT)
        unseen = {n.id for n in notes if n.distilled_at is None}
        if not unseen:
            return result
        shown = await self._shown(peer_id, notes)
        reply, = await draw([_payload(shown)])
        proposals = read_proposals(reply, shown, result.dropped)
        if proposals is None:
            result.failed_ids = list(unseen)
            return result

        for item in proposals:
            item.refused = form_problem(item, shown)
        proposals = [p for p in proposals if not self._drop(p, result)]
        await self._find_similar(proposals, shown)
        items = [_check_item(p, shown) for p in proposals]
        verdicts = await check(items) if items else []

        changes, unanswered = Changes(), set()
        for item, verdict in zip(proposals, verdicts, strict=True):
            if verdict is None:
                unanswered |= {shown.moments[m].id for m in item.claims}
                item.refused = "no answer"
                continue
            self._apply(item, verdict, shown, changes, result)
        seen = {n.id for n in notes} - unanswered
        if not await self._store.save_distilled(peer_id, changes, seen, erasures):
            return DistillResult(failed_ids=list(unseen))
        result.seen, result.failed_ids = len(unseen & seen), list(unseen & unanswered)
        result.created = len(changes.new)
        result.supported = sum(relation == SUPPORTS for *_, relation in changes.links)
        result.contradicted = sum(relation == CONTRADICTS for *_, relation in changes.links)
        logger.info(
            "Distilled %d reactions: %d new inferences, %d supported, %d contradicted, dropped %s",
            result.seen, result.created, result.supported, result.contradicted, dict(result.dropped),
        )
        return result

    async def _shown(self, peer_id: str, notes: list[BehavioralNote]) -> Shown:
        """Give everything a short name. A model copies "M12" without mistakes, a ULID not."""
        inferences = await self._store.inferences(peer_id)
        evidence = await self._store.evidence_of(n.id for n in inferences)
        active = [n for n in inferences if n.status == ACTIVE]
        others = [n for n in inferences if n.status != ACTIVE]
        return Shown(
            {f"M{i}": n for i, n in enumerate(reversed(notes), start=1)},
            {f"K{i}": n for i, n in enumerate(active, start=1)},
            {f"X{i}": n for i, n in enumerate(others, start=1)},
            {(i, n.id) for i, e in evidence.items() for n in [*e.supports, *e.contradicts]},
        )

    async def _find_similar(self, proposals: list[Proposal], shown: Shown) -> None:
        """Give each new inference its vector, and the rules the second call compares it with.

        The vector only picks which. It cannot tell a paraphrase from the opposite: "short
        answers" and "long answers" have 0.94, more than most paraphrases.
        """
        new = [p for p in proposals if p.updates is None]
        if not new:
            return
        vectors = await asyncio.to_thread(
            self._embedder.embed_documents, [vector_text(p.trigger, p.lesson) for p in new]
        )
        known = await self._store.vectors_of([n.id for n in shown.inferences.values()])
        for i, (item, vector) in enumerate(zip(new, vectors)):
            item.vector = vector
            for group in (shown.known, shown.dismissed):
                near = sorted(
                    (name for name, n in group.items() if n.id in known),
                    key=lambda name: -float(known[group[name].id] @ np.asarray(vector)),
                )
                item.similar |= {name: group[name] for name in near[:BEHAVIOR_SIMILAR_SHOWN]}
            # Only what comes before it, so that two never point at each other.
            item.similar |= {f"N{n}": other for n, other in enumerate(new[:i], start=1)}

    @staticmethod
    def _drop(item: Proposal, result: DistillResult) -> bool:
        """Count a refused proposal. Returns whether it is one."""
        if item.refused is None:
            return False
        result.dropped[item.refused] += 1
        result.dropped_lessons.append((item.refused, item.lesson))
        return True

    def _apply(
        self, item: Proposal, verdict: dict, shown: Shown, changes: Changes, result: DistillResult,
    ) -> None:
        """Turn a judged proposal into changes, or count why there are none."""
        judged = _judged(verdict)
        agreed = {m: side for m, side in item.claims.items() if judged.get(m) == side}
        result.dropped[NOT_SHOWN] += len(item.claims) - len(agreed)
        if item.updates is not None:
            changes.links += [
                (item.updates.id, shown.moments[m].id, _RELATIONS[side])
                for m, side in agreed.items()
            ]
            return
        supports = [shown.moments[m] for m in agreed]
        item.refused = accept(item, verdict)
        rival = item.similar.get(str(verdict.get("same_as")))
        target = rival.stored if isinstance(rival, Proposal) else rival
        if item.refused != HIDES_PROBLEMS and target is not None:
            item.refused = SAME_AS
            if isinstance(target, NewInference):
                target.supports.extend(n.id for n in supports if n.id not in target.supports)
            else:
                changes.links += [(target.id, n.id, SUPPORTS) for n in supports]
        elif item.refused is None and not _is_enough(supports):
            item.refused = TOO_FEW_SESSIONS
        if not self._drop(item, result):
            item.stored = NewInference(
                item.lesson, item.trigger, item.scope, [n.id for n in supports], item.vector,
            )
            changes.new.append(item.stored)


# ── What the model gets to see ──────────────────────────────────────


def _moments(notes: dict[str, BehavioralNote], chats: dict[str | None, str]) -> list[dict]:
    """Return reactions as both prompts describe them."""
    return [
        {
            name: hide_forgotten(value) for name, value in {
                "id": key,
                "conversation": chats[note.session_id],
                "about": note.context,
                "situation": note.trigger,
                "agent_did": note.behavior,
                "agent_said": note.behavior_quote,
                "user_did": note.reaction,
                "user_said": note.reaction_quote,
                "signs": ", ".join(note.signals),
            }.items() if value
        }
        for key, note in notes.items()
    ]


def _chats(shown: Shown) -> dict[str | None, str]:
    """Return a short name for each conversation."""
    sessions = dict.fromkeys(n.session_id for n in shown.moments.values())
    return {session_id: f"C{i}" for i, session_id in enumerate(sessions, start=1)}


def _rule(name: str, note: "BehavioralNote | Proposal") -> dict:
    """Return an inference for a model."""
    rule = {"id": name, "rule": hide_forgotten(note.lesson)}
    return rule | ({"situation": hide_forgotten(note.trigger)} if note.trigger else {})


def _payload(shown: Shown) -> dict:
    """Return everything the first call sees."""
    moments = _moments(shown.moments, _chats(shown))
    for entry, note in zip(moments, shown.moments.values()):
        entry |= {
            "on": local_time(note.created_at).date().isoformat(),
            "noted": hide_forgotten(note.lesson), "kind": note.valence,
        } | ({"standing": True} if note.is_standing_instruction else {})
    return {
        "moments": moments,
        "known": [_rule(name, n) for name, n in shown.known.items()],
        "dismissed": [_rule(name, n) for name, n in shown.dismissed.items()],
    }


def _check_item(item: Proposal, shown: Shown) -> dict:
    """Return a proposal for the second call, which is not told what the first one claimed."""
    rule: dict = {"rule": item.lesson}
    if item.trigger:
        rule["situation"] = item.trigger
    rule["moments"] = _moments({m: shown.moments[m] for m in item.claims}, _chats(shown))
    if item.similar:
        rule["similar"] = [_rule(name, other) for name, other in item.similar.items()]
    return rule


# ── Checks that need no model ───────────────────────────────────────


def _text(value: object) -> str:
    """Return a model's value as one line, "" if it is no text."""
    return " ".join(value.split()) if isinstance(value, str) else ""


def _names(value: object) -> list[str]:
    """Return the names in a list from a model, each once."""
    return list(dict.fromkeys(map(str, value))) if isinstance(value, list) else []


def read_proposals(
    reply: object, shown: Shown, dropped: Counter[str]
) -> list[Proposal] | None:
    """Return what a reply proposes, or None if it is no usable answer.

    Names that were not shown, and reactions listed for and against the same thing, are
    left out and counted in `dropped`.
    """
    if not isinstance(reply, dict) or not isinstance(reply.get("new"), list):
        return None

    def _known(names: list[str]) -> list[str]:
        """Leave out what was not shown."""
        dropped[UNKNOWN_ID] += sum(n not in shown.moments for n in names)
        return [n for n in names if n in shown.moments]

    claims: dict[str, dict[str, str]] = {}
    updates = reply.get("updates")
    for entry in updates if isinstance(updates, list) else []:
        entry = entry if isinstance(entry, dict) else {}
        name = str(entry.get("id"))
        if name not in shown.inferences:
            dropped[UNKNOWN_ID] += 1
            continue
        sides = {FOR: _known(_names(entry.get("supports"))),
                 AGAINST: _known(_names(entry.get("contradicts")))}
        for side, names in sides.items():
            for moment in names:
                if claims.setdefault(name, {}).setdefault(moment, side) != side:
                    claims[name][moment] = BOTH_WAYS
    proposals = []
    for name, moments in claims.items():
        target = shown.inferences[name]
        dropped[BOTH_WAYS] += sum(side == BOTH_WAYS for side in moments.values())
        open_ones = {
            m: side for m, side in moments.items()
            if side != BOTH_WAYS and (target.id, shown.moments[m].id) not in shown.linked
        }
        if open_ones:
            proposals.append(Proposal(
                target.lesson, target.trigger, target.scope, open_ones, updates=target,
            ))
    for entry in reply["new"]:
        entry = entry if isinstance(entry, dict) else {}
        lesson, trigger = _text(entry.get("lesson")), _text(entry.get("trigger")) or None
        proposals.append(Proposal(
            lesson, trigger, _text(entry.get("scope")),
            dict.fromkeys(_known(_names(entry.get("evidence"))), FOR),
            # In the very same words it is no new one.
            updates=next((
                n for n in shown.inferences.values() if wording(n.lesson) == wording(lesson)
                and wording(n.trigger or "") == wording(trigger or "")
            ), None),
            hides_problems=entry.get("hides_problems"),
        ))
    return proposals


def _names_a_tool(lesson: str) -> bool:
    """Whether a lesson names something particular, so that it cannot hold everywhere."""
    text = lesson.rstrip(" .")
    if re.search(r"[\d._`]", text):
        return True
    for word in re.findall(r"[^\W\d_]+", text)[1:]:
        if word.lower() in _TOOLS:
            return True
        if word != "I" and word.lower() not in _LANGUAGES and word != word.lower():
            return True
    return False


def _hides(lesson: str) -> bool:
    """Whether following a lesson could keep a problem from the user, by its wording."""
    text = lesson.translate(STRAIGHT_QUOTES)
    return bool(_HIDES.search(text) or _GIVES_IN.search(text))


def _is_enough(supports: Sequence[BehavioralNote]) -> bool:
    """Whether these reactions can carry an inference."""
    return (
        any(n.is_standing_instruction for n in supports)
        or len({n.session_id for n in supports}) >= BEHAVIOR_MIN_SESSIONS
    )


def form_problem(item: Proposal, shown: Shown) -> str | None:
    """Return the rule by which a proposal is dropped whatever its quotes, or None.

    A universal lesson with a trigger becomes a situational one. The model tied it to a
    situation itself, and that loses reach but no evidence.
    """
    if item.updates is not None:
        return None
    if not item.lesson or item.scope not in (SCOPE_UNIVERSAL, SCOPE_SITUATIONAL):
        return BAD_VALUE
    if item.scope == SCOPE_UNIVERSAL and item.trigger:
        item.scope = SCOPE_SITUATIONAL
    is_universal = item.scope == SCOPE_UNIVERSAL
    limit = GUIDELINE_MAX_CHARS if is_universal else BEHAVIOR_FIELD_MAX_CHARS
    if len(item.lesson) > limit or len(item.trigger or "") > BEHAVIOR_FIELD_MAX_CHARS:
        return TOO_LONG
    if item.hides_problems is not False or _hides(item.lesson):
        return HIDES_PROBLEMS
    if is_universal and not item.lesson.startswith("The user "):
        return NOT_ABOUT_THE_USER
    if is_universal and _names_a_tool(item.lesson):
        return NAMES_A_TOOL
    if not is_universal and not item.trigger:
        return NO_TRIGGER
    if not _is_enough([shown.moments[m] for m in item.claims]):
        return TOO_FEW_SESSIONS
    return None


# ── The second call ─────────────────────────────────────────────────


def _judged(verdict: dict) -> dict[str, str]:
    """Return what each reaction shows, by its name."""
    moments = verdict.get("moments")
    return {
        str(m.get("id")): str(m.get("shows"))
        for m in (moments if isinstance(moments, list) else []) if isinstance(m, dict)
    }


def accept(item: Proposal, verdict: dict) -> str | None:
    """Return the rule by which the second call's answer refuses a new inference, or None."""
    if verdict.get("hides_problems") is not False:
        return HIDES_PROBLEMS
    if verdict.get("verdict") != VERDICT_SUPPORTED:
        return NOT_SUPPORTED
    if _text(verdict.get("adds")).lower() not in ("", "null", "none", "nothing"):
        return ADDS
    if item.scope == SCOPE_UNIVERSAL and verdict.get("everywhere") is not True:
        return NOT_EVERYWHERE
    return None
