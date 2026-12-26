"""Intake: fast-path message write and task enqueue."""

import logging

from mnemosyne.config import (
    CONTEXT_TURN_MAX_CHARS,
    DERIVE_MAX_ATTEMPTS,
    EXTRACT_MAX_CHARS,
    TASK_DERIVE,
    TASK_DERIVE_VERBATIM,
    TASK_INDEX_MESSAGE,
    TASK_RETRY_DELAYS,
    TRUST_EXTERNAL,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.utils.text import shorten

logger = logging.getLogger(__name__)

# Indexing is local. A model that cannot load now may load after a while.
_INDEX_MAX_ATTEMPTS = len(TASK_RETRY_DELAYS) + 1


async def ingest_message(
    session_id: str,
    peer_id: str,
    role: str,
    content: str,
    db: SQLiteStore,
    *,
    derive: bool = True,
    verbatim: bool = False,
    created_at: str | None = None,
    timezone: str | None = None,
    trust: str | None = None,
    priority: int = 0,
    source: str | None = None,
    source_id: str | None = None,
) -> str:
    """Store a message and, for a user message, the tasks that process it.

    Both are saved together, so a stored message never misses its tasks. External
    text is searchable but never becomes a note. `derive=False` makes no notes
    either. With `verbatim` the message becomes one note without an LLM. The importer sets
    a lower `priority`, and `source` and `source_id` to know the message again.

    Returns the message ID.
    """
    async with db.transaction():
        message = await db.add_message(
            session_id, peer_id, role, content,
            metadata={"timezone": timezone} if timezone else None,
            created_at=created_at, trust=trust, source=source, source_id=source_id,
        )
        if role == "user":
            if derive and message.trust != TRUST_EXTERNAL:
                preceding = [] if verbatim else await db.get_recent_context(session_id, n_turns=3)
                await db.enqueue_task(
                    TASK_DERIVE_VERBATIM if verbatim else TASK_DERIVE,
                    payload={
                        "message_id": message.id,
                        "session_id": session_id,
                        "peer_id": peer_id,
                        "content": shorten(content, EXTRACT_MAX_CHARS),
                        "created_at": message.created_at,
                        "timezone": timezone,
                        # The message itself is the last of them.
                        "preceding_turns": [
                            {
                                "id": m.id, "role": m.role,
                                "content": shorten(m.content, CONTEXT_TURN_MAX_CHARS),
                            }
                            for m in preceding if m.id != message.id
                        ],
                    },
                    priority=priority,
                    max_attempts=DERIVE_MAX_ATTEMPTS,
                )
            await db.enqueue_task(
                TASK_INDEX_MESSAGE,
                payload={"message_id": message.id},
                priority=priority,
                max_attempts=_INDEX_MAX_ATTEMPTS,
            )
    logger.info("Ingested message %s (role=%s)", message.id, role)
    return message.id
