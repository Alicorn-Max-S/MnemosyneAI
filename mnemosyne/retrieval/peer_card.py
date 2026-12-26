"""The Peer Card: what an agent should know without having to search for it.

It is built from the live statements each time it is read, so every line has checked
evidence, and one whose evidence the user corrects is gone at once. No model writes it.
"""

import re

from mnemosyne.config import (
    LIMIT_KINDS,
    LIMIT_PROMISE,
    LIMITS_WITH_QUOTES,
    PROFILE_LIMIT_SECTIONS,
    PROFILE_MAX_FACTS,
    PROFILE_SECTIONS,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import PeerCard, RetrievalResult
from mnemosyne.retrieval.evidence import add_evidence
from mnemosyne.retrieval.render import render_note, unscored
from mnemosyne.utils.dates import last_day, today

SECTION_TITLES = {
    "limits": "Limits",
    "limits_of_others": "Limits of people and pets around the user",
    "preferences": "Preferences",
    "identity": "Identity",
    "professional": "Professional",
    "relationships": "Relationships",
}


# What tells that a date is a beginning: "every Sunday from now on".
_GOES_ON = re.compile(r"\b(?:from|since|starting|every|each|always)\b", re.IGNORECASE)


def _is_kept(result: RetrievalResult) -> bool:
    """Whether a promise is over by the date the user gave. One without a date stays."""
    if LIMIT_PROMISE not in result.note.tags:
        return False
    dated = [e.note for e in result.evidence if e.note.event_start]
    ends = [
        n.event_end or (None if _GOES_ON.search(n.content) else n.event_start) for n in dated
    ]
    return bool(ends) and all(end is not None and last_day(end) < today() for end in ends)


def _kind_place(result: RetrievalResult) -> int:
    """Return where a limit goes, by its kind."""
    return min(
        (LIMIT_KINDS.index(t) for t in result.note.tags if t in LIMIT_KINDS),
        default=len(LIMIT_KINDS),
    )


async def build_peer_card(
    db: SQLiteStore, peer_id: str, all_quotes: bool = False
) -> PeerCard:
    """Collect the statements that have a place on the card, sections in order.

    Limits are never cut: one that is missing can hurt. Only a promise leaves when its
    date has passed. With more than LIMITS_WITH_QUOTES the lines stand without the user's
    words, unless `all_quotes` is set or the user also said the opposite. The rest shares
    PROFILE_MAX_FACTS lines, the most important first.
    """
    lines = [
        n for n in await db.get_statements(peer_id)
        if n.card_section in PROFILE_SECTIONS
    ]
    limits = [n for n in lines if n.card_section in PROFILE_LIMIT_SECTIONS]
    others = sorted(
        (n for n in lines if n.card_section not in PROFILE_LIMIT_SECTIONS),
        key=lambda n: n.importance, reverse=True,
    )[:PROFILE_MAX_FACTS]
    results = await add_evidence(db, [unscored(n, "card") for n in limits + others])
    shown = [
        r for r in results if r.note.card_section not in PROFILE_LIMIT_SECTIONS or not _is_kept(r)
    ]
    shown_limits = [r for r in shown if r.note.card_section in PROFILE_LIMIT_SECTIONS]
    if len(shown_limits) > LIMITS_WITH_QUOTES and not all_quotes:
        shown = [
            r if r.note.card_section not in PROFILE_LIMIT_SECTIONS or r.said_otherwise
            else r.model_copy(update={"evidence": []}) for r in shown
        ]
    sections = {
        section: [r for r in shown if r.note.card_section == section]
        for section in PROFILE_SECTIONS
    }
    for section in PROFILE_LIMIT_SECTIONS:
        sections[section].sort(key=_kind_place)  # newest first within a kind
    return PeerCard(sections={name: found for name, found in sections.items() if found})


def render_peer_card(card: PeerCard) -> str:
    """Return the card for a model, "" when it is empty."""
    blocks = [
        "\n".join([f"{SECTION_TITLES[section]}:", *(f"- {render_note(r)}" for r in results)])
        for section, results in card.sections.items()
    ]
    return "\n\n".join(blocks)
