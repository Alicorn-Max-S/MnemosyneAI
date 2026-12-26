"""Claude's data export: conversations.json, alone, in a folder or in a .zip.

Checked against an export of December 2026. The format is undocumented and changes.
"""

import logging
from collections.abc import Iterator
from pathlib import Path

from mnemosyne.importer.source import (
    SourceConversation,
    SourceMessage,
    begins_with_key,
    read_conversations,
    read_time,
)

logger = logging.getLogger(__name__)

_ROLES = {"human": "user", "assistant": "assistant"}


def _text_of(message: dict) -> str:
    """Return what was typed or answered.

    `content` also holds thinking, tool calls and their results, files, and prompts that
    the app put in ("injected_prompt_block"). Only its text blocks count. The `text`
    field is for old messages without blocks: it is not used as soon as there are any.
    """
    blocks = message.get("content")
    if not blocks:
        return str(message.get("text") or "").strip()
    return "\n\n".join(
        block["text"] for block in blocks
        if block.get("type") == "text" and isinstance(block.get("text"), str)
    ).strip()


class ClaudeAdapter:
    """Reads an export from claude.ai."""

    def __init__(self) -> None:
        """Start with nothing skipped."""
        self.skipped = 0

    def detect(self, path: Path) -> bool:
        """Whether the path looks like an export from claude.ai."""
        return begins_with_key(path, "chat_messages")

    def parse(self, path: Path) -> Iterator[SourceConversation]:
        """Yield each conversation in its final version."""
        self.skipped = 0
        for raw in read_conversations(path):
            try:
                conversation = SourceConversation(
                    source_id=raw["uuid"], title=str(raw.get("name") or ""),
                    started_at=read_time(raw["created_at"]),
                    messages=self._final_version(raw["chat_messages"]),
                )
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                self.skipped += 1
                logger.warning("Skipped a conversation: %s", type(exc).__name__)
                continue
            yield conversation

    def _final_version(self, raw: list[dict]) -> list[SourceMessage]:
        """Follow the parents back from the latest message.

        An edit or a retry starts a new branch, and all of them are in the export.
        """
        known: dict[str, tuple[SourceMessage, str | None]] = {}
        for entry in raw:
            try:
                message = SourceMessage(
                    entry["uuid"], _ROLES[entry["sender"]], _text_of(entry),
                    read_time(entry["created_at"]),
                )
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                self.skipped += 1
                logger.warning("Skipped a message: %s", type(exc).__name__)
                continue
            known[message.source_id] = (message, entry.get("parent_message_uuid"))
        if not known:
            return []
        # The last of those with the latest time: the export lists them in order.
        at = max(reversed(known), key=lambda i: known[i][0].created_at)
        found: list[SourceMessage] = []
        while at in known:
            message, parent = known.pop(at)  # taken out, so that a circle ends
            found.append(message)
            at = parent
        return found[::-1]
