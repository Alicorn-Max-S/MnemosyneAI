"""Stores direct notes, as reviews leave them, for the tests of what is made of them."""

import itertools
from datetime import UTC, datetime, timedelta

import numpy as np

from mnemosyne.behavior.store import BehaviorStore, Changes, NewInference, vector_text
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.utils.ids import generate_id
from tests.fakes import FakeEmbedder

_COUNT = itertools.count()


async def react(
    db: SQLiteStore, peer_id: str, lesson: str = "Keep answers short", days_ago: float = 1,
    context: str = "coding", session_id: str | None = None, **fields: object,
) -> str:
    """Store a direct note in a conversation of its own, unless one is given. Returns its ID."""
    at = (datetime.now(UTC) - timedelta(days=days_ago)).isoformat(timespec="milliseconds")
    at = at.replace("+00:00", "Z")
    if session_id is None:
        session_id = (await db.create_session(peer_id, created_at=at)).id
    answer = await db.add_message(session_id, peer_id, "assistant", "A long answer.", created_at=at)
    said = await db.add_message(session_id, peer_id, "user", "That is too long.", created_at=at)
    row = {
        "id": generate_id(), "peer_id": peer_id, "kind": "direct", "valence": "mistake",
        "context": context, "trigger": f"User asked question {next(_COUNT)}",
        "behavior": "Gave a long answer", "reaction": "User wants it shorter",
        "behavior_quote": "A long answer", "reaction_quote": "That is too long",
        "confirmation": "explicit_feedback", "session_id": session_id,
        "behavior_message_id": answer.id, "source_message_id": said.id, "created_at": at,
        "lesson": lesson,
    } | fields
    row["embedding"] = np.asarray(FakeEmbedder().embed_document(
        vector_text(row["trigger"], row["lesson"])), dtype=np.float32).tobytes()
    async with db.transaction():
        await db.connection.execute(
            "INSERT INTO behavioral_notes ({}) VALUES ({})".format(
                ", ".join(row), ", ".join("?" * len(row))), list(row.values()),
        )
    return row["id"]


async def infer(
    db: SQLiteStore, peer_id: str, lesson: str, supports: list[str], trigger: str | None = None,
) -> str:
    """Store an inference that rests on direct notes, universal without a trigger."""
    store = BehaviorStore(db)
    known = {n.id for n in await store.inferences(peer_id)}
    vector = FakeEmbedder().embed_document(vector_text(trigger, lesson))
    scope = "situational" if trigger else "universal"
    assert await store.save_distilled(
        peer_id, Changes(new=[NewInference(lesson, trigger, scope, supports, vector)]),
        supports, db.erasures,
    )
    found, = {n.id for n in await store.inferences(peer_id)} - known
    return found
