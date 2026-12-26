"""A plain format for anything else: one message per line.

{"conversation_id": "a", "role": "user", "content": "...", "created_at": "2025-06-01T12:00:00Z"}

`created_at` can also be Unix seconds. `id` and `title` are optional. Without `id` a
message is known by its place in the conversation, so a later file may only add to the end.
"""

import json
import logging
from collections.abc import Iterator
from pathlib import Path

from mnemosyne.importer.source import SourceConversation, SourceMessage, read_time

logger = logging.getLogger(__name__)


class JsonlAdapter:
    """Reads a .jsonl file."""

    def __init__(self) -> None:
        """Start with nothing skipped."""
        self.skipped = 0

    def detect(self, path: Path) -> bool:
        """Whether the path is a .jsonl file."""
        return path.is_file() and path.suffix == ".jsonl"

    def parse(self, path: Path) -> Iterator[SourceConversation]:
        """Yield the conversations in the order in which they begin in the file."""
        self.skipped = 0
        titles: dict[str, str] = {}
        found: dict[str, list[SourceMessage]] = {}
        places: dict[str, int] = {}
        with path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    chat, role, content = entry["conversation_id"], entry["role"], entry["content"]
                    if not (isinstance(chat, str) and chat and isinstance(content, str)):
                        raise TypeError
                    # Counted for a bad line too, or fixing it would rename those after it.
                    places[chat] = place = places.get(chat, 0) + 1
                    if role not in ("user", "assistant"):
                        raise ValueError
                    message = SourceMessage(
                        str(entry.get("id") or f"{chat}:{place}"), role, content.strip(),
                        read_time(entry.get("created_at")),
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    self.skipped += 1
                    logger.warning("Skipped a line: %s", type(exc).__name__)
                    continue
                found.setdefault(chat, []).append(message)
                titles.setdefault(chat, str(entry.get("title") or ""))
        for chat, messages in found.items():
            yield SourceConversation(
                chat, titles[chat], min(m.created_at for m in messages), messages
            )
