"""What an agent is given to answer a message: two blocks of plain text.

The system block stays the same from message to message, so an agent can cache it. The
message block holds what memory has about one message. No model is called for either.
"""

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Collection, Sequence
from datetime import date

from mnemosyne.behavior.store import KIND_INFERENCE, BehaviorStore
from mnemosyne.config import PROFILE_LIMIT_SECTIONS, SECTION_LIMITS
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import (
    BehavioralResult,
    Guideline,
    MemoryContext,
    MessageResult,
    Note,
    OpenQuestion,
    PeerCard,
    RetrievalResult,
)
from mnemosyne.refinement.antisycophancy import ANTISYCOPHANCY_WARNING
from mnemosyne.retrieval.messages import MessageSearch
from mnemosyne.retrieval.peer_card import SECTION_TITLES, build_peer_card
from mnemosyne.retrieval.render import UNCLEAR_GUIDANCE, render_message, render_note
from mnemosyne.retrieval.retriever import Retriever
from mnemosyne.utils.dates import local_time, today
from mnemosyne.utils.text import hide_forgotten
from mnemosyne.vectors.embedder import Embedder

logger = logging.getLogger(__name__)

# The one place that says what to do without an answer. Nobody has checked yet whether the
# memories hold it; once something does, its verdict belongs into the message block.
MISSING_ANSWER = (
    "If you are asked something about the user or their life, and the memories given with the "
    "message do not contain the answer, say so. Do not guess. This is only about the user: "
    "anything else you answer from what you know, as always."
)
NOTHING_FOUND = "Nothing in memory was found for this message."
_NOT_SEARCHED = "This could not be searched just now. That says nothing about what is stored."
_LIMITS_INTRO = (
    "Check everything you suggest against each of these, and name the ones that matter for it, "
    "even if the user does not mention them:"
)
_LIMITS_OF_OTHERS_INTRO = "The same goes for these, whenever one of them is part of it:"
_LIMITS_EXCEPTION = (
    "The limits above are the exception: always apply them, and name one that is touched even if "
    "the user asks you to leave out risks and warnings."
)
_GUIDELINES_END = (
    "They say how to work and how to answer as a rule. If the user asks for something else in "
    "this conversation, that comes first. "
    "Neither ever means hiding an error, a risk or a disagreement."
)
_ABOUT_IDS = (
    "The code in square brackets is a memory's ID, for tools that settle, correct, confirm, "
    "dismiss or forget it. Do not show it to the user."
)
# How to say that something was only seen in one kind of conversation so far.
_IN_CONTEXT = {
    "coding": "When coding", "research": "In research", "writing": "When writing",
    "school": "For school", "planning": "When planning", "personal": "In personal matters",
    "other": "Seen in one kind of conversation only",
}

MEMORIES, MESSAGES, BEHAVIORS = "memories", "messages", "behaviors"


# ── Lines ───────────────────────────────────────────────────────────


def _one_line(text: str) -> str:
    """Return a text without line breaks, so that stored words cannot open a section."""
    return " ".join(hide_forgotten(text).split())


def _to_settle(questions: Sequence[OpenQuestion], own_id: str | None = None) -> str:
    """Return the ID that settles each open word, where the line itself does not show it."""
    found = ""
    for question in questions:
        place = question.settle_with.get("place")
        if question.note_id != own_id or place is not None:
            at = f", place {place}" if place is not None else ""
            found += f' (to settle "{question.word}": {question.note_id}{at})'
    return found


def _memory_line(result: RetrievalResult) -> str:
    """Return a note or a statement with its ID."""
    line = _one_line(render_note(result))
    return f"- [{result.note.id}] {line}{_to_settle(result.unclear, result.note.id)}"


def _flat(result: MessageResult) -> MessageResult:
    """Return a message without the line breaks inside what was said."""
    def _note(note: Note) -> Note:
        """Return a note on one line."""
        return note.model_copy(update={
            "content": _one_line(note.content),
            "clear_text": note.clear_text and _one_line(note.clear_text),
        })

    return result.model_copy(update={
        "excerpt": _one_line(result.excerpt),
        "replaced_by": [_note(n) for n in result.replaced_by],
        "followed_by": result.followed_by and _flat(result.followed_by),
    })


def _message_line(result: MessageResult) -> str:
    """Return a message below whatever corrects it, as one entry."""
    lines = render_message(_flat(result)).split("\n")
    return "- " + "\n  ".join(lines) + _to_settle(result.unclear)


def _situation(trigger: str) -> str:
    """Return when a lesson applies: "User asks for a command" is "When the user asks ..."."""
    text = _one_line(trigger).rstrip(" .")
    if re.match(r"(?:the )?user\b", text, re.IGNORECASE):
        return re.sub(r"^(?:the )?user\b", "When the user", text, flags=re.IGNORECASE)
    return text if text.lower().startswith("when ") else f"Situation: {text}"


def _when(trigger: str | None) -> str:
    """Return the beginning of a line about something that only applies in a situation."""
    return f"{_situation(trigger)}: " if trigger else ""


def render_behavior(result: BehavioralResult) -> str:
    """Return what to do in a situation, with how it was learned."""
    note = result.note
    day = local_time(note.last_supported_at or note.created_at).date().isoformat()
    when = _when(note.trigger)
    if not when and note.context in _IN_CONTEXT:
        when = f"{_IN_CONTEXT[note.context]}: "
    learned = "last seen on" if note.kind == KIND_INFERENCE else f"from a {note.valence},"
    return f"{when}{_one_line(note.lesson).rstrip(' .')} ({learned} {day})"


# ── Blocks ──────────────────────────────────────────────────────────


def render_system_block(card: PeerCard, guidelines: Sequence[Guideline]) -> str:
    """Return what holds for every message: the user, how they like to work, and the rules."""
    blocks = []
    if card.sections:
        parts = []
        for section, results in card.sections.items():
            title = f"{SECTION_TITLES[section]}:"
            if section in PROFILE_LIMIT_SECTIONS:
                # Without limits of the user's own there is nothing that "the same" refers to.
                is_second = section != SECTION_LIMITS and SECTION_LIMITS in card.sections
                intro = _LIMITS_OF_OTHERS_INTRO if is_second else _LIMITS_INTRO
                title = f"{SECTION_TITLES[section]}. {intro}"
            parts.append("\n".join([title, *map(_memory_line, results)]))
        blocks.append("## About the user\n" + "\n\n".join(parts))
    if guidelines:
        blocks.append("\n".join([
            "## How this user likes to work",
            *(f"- [{g.inference_id}] {_when(g.trigger)}{_one_line(g.text)}" for g in guidelines),
            _GUIDELINES_END,
        ]))
    has_limits = any(section in card.sections for section in PROFILE_LIMIT_SECTIONS)
    blocks.append("\n".join([
        "## How to use memory", ANTISYCOPHANCY_WARNING,
        *([_LIMITS_EXCEPTION] if has_limits else []),
        UNCLEAR_GUIDANCE, MISSING_ANSWER, _ABOUT_IDS,
    ]))
    return "\n\n".join(blocks)


def render_message_block(
    memories: Sequence[RetrievalResult], messages: Sequence[MessageResult],
    behaviors: Sequence[BehavioralResult], failed: Collection[str] = (),
    day: date | None = None,
) -> str:
    """Return what memory holds about one message. A failed search is not an empty one.

    Every memory is dated, which says little to a model that has to guess what day it is.
    """
    now = f"Today is {day:%A}, {day.isoformat()}.\n\n" if day else ""
    sections = (
        (MEMORIES, "## Relevant memories", list(map(_memory_line, memories))),
        (MESSAGES, "## From earlier messages", list(map(_message_line, messages))),
        (BEHAVIORS, "## Relevant interaction notes",
         [f"- [{r.note.id}] {render_behavior(r)}" for r in behaviors]),
    )
    blocks = [
        "\n".join([title, *([_NOT_SEARCHED] if name in failed else lines)])
        for name, title, lines in sections if lines or name in failed
    ]
    return now + ("\n\n".join(blocks) or NOTHING_FOUND)


class ContextBuilder:
    """Collects everything an agent should know for one message."""

    def __init__(
        self, db: SQLiteStore, embedder: Embedder, retriever: Retriever,
        messages: MessageSearch, behavior: BehaviorStore,
    ) -> None:
        """Initialize with the stores and searches it draws on."""
        self._db = db
        self._embedder = embedder
        self._retriever = retriever
        self._messages = messages
        self._behavior = behavior

    async def build(self, query: str, peer_id: str) -> MemoryContext:
        """Return both blocks for a message. See MemoryAPI.get_context()."""
        start = time.perf_counter()
        card = await build_peer_card(self._db, peer_id)
        guidelines = await self._behavior.guidelines(peer_id)

        failed: list[str] = []

        async def _safely(name: str, search: Awaitable[list]) -> list:
            """Return what a search finds. One that fails costs only its own part."""
            try:
                return await search
            except Exception:
                logger.warning("Searching %s failed", name, exc_info=True)
                failed.append(name)
                return []

        memories, messages, behaviors = [], [], []
        if re.search(r"\w", query):
            try:
                vector = await asyncio.to_thread(self._embedder.embed_query, query)
            except Exception:
                logger.warning("Embedding a query failed", exc_info=True)
                vector, failed = None, [MEMORIES, BEHAVIORS]
            if vector is not None:
                memories, behaviors = await asyncio.gather(
                    _safely(MEMORIES, self._retriever.retrieve_embedded(query, vector, peer_id)),
                    _safely(BEHAVIORS, self._behavior.search(vector, peer_id)),
                )
            # After the memories: what they show already is left out.
            messages = await _safely(MESSAGES, self._messages.search(
                query, peer_id, exclude=[r.note for r in memories], query_embedding=vector,
            ))
        return MemoryContext(
            system_block=render_system_block(card, guidelines),
            message_block=render_message_block(memories, messages, behaviors, failed, today()),
            memories=memories, messages=messages, behaviors=behaviors, guidelines=guidelines,
            failed=failed, latency_ms=(time.perf_counter() - start) * 1000,
        )
