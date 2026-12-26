"""The Peer Card: what an agent should know without having to search for it.

It is built from the live statements each time it is read, so every line has checked
evidence, and one whose evidence the user corrects is gone at once. No model writes it.
"""

from mnemosyne.config import (
    PROFILE_LIMIT_SECTIONS,
    PROFILE_MAX_FACTS,
    PROFILE_SECTIONS,
    STATEMENT_PATTERN,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import PeerCard
from mnemosyne.retrieval.evidence import add_evidence
from mnemosyne.retrieval.render import render_note, unscored

SECTION_TITLES = {
    "limits": "Limits",
    "limits_of_others": "Limits of people and pets around the user",
    "preferences": "Preferences",
    "identity": "Identity",
    "professional": "Professional",
    "relationships": "Relationships",
}


async def build_peer_card(db: SQLiteStore, peer_id: str) -> PeerCard:
    """Collect the statements that have a place on the card, sections in order.

    Limits are never cut: one that is missing can hurt. The rest shares
    PROFILE_MAX_FACTS lines, the most important first.
    """
    lines = [
        n for n in await db.get_statements(peer_id)
        if n.card_section in PROFILE_SECTIONS and n.statement_kind != STATEMENT_PATTERN
    ]
    limits = [n for n in lines if n.card_section in PROFILE_LIMIT_SECTIONS]
    others = sorted(
        (n for n in lines if n.card_section not in PROFILE_LIMIT_SECTIONS),
        key=lambda n: n.importance, reverse=True,
    )[:PROFILE_MAX_FACTS]
    results = await add_evidence(db, [unscored(n, "card") for n in limits + others])
    sections = {
        section: [r for r in results if r.note.card_section == section]
        for section in PROFILE_SECTIONS
    }
    return PeerCard(sections={name: found for name, found in sections.items() if found})


def render_peer_card(card: PeerCard) -> str:
    """Return the card for a model, "" when it is empty."""
    blocks = [
        "\n".join([f"{SECTION_TITLES[section]}:", *(f"- {render_note(r)}" for r in results)])
        for section, results in card.sections.items()
    ]
    return "\n\n".join(blocks)
