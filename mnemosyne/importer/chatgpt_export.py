"""ChatGPT's data export: conversations.json, or numbered conversations-NNN.json files.

Written from descriptions of the format, not yet checked against a real export.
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

_TEXT_TYPES = {"text", "multimodal_text"}


def _text_of(message: dict) -> str:
    """Return what was typed or answered, without images, code runs and thinking."""
    content = message.get("content") or {}
    if content.get("content_type") not in _TEXT_TYPES:
        return ""
    return "\n\n".join(p for p in content.get("parts") or [] if isinstance(p, str) and p).strip()


class ChatGPTAdapter:
    """Reads an export from ChatGPT."""

    def __init__(self) -> None:
        """Start with nothing skipped."""
        self.skipped = 0

    def detect(self, path: Path) -> bool:
        """Whether the path looks like an export from ChatGPT."""
        return begins_with_key(path, "mapping")

    def parse(self, path: Path) -> Iterator[SourceConversation]:
        """Yield each conversation in the version the user ended on."""
        self.skipped = 0
        for raw in read_conversations(path):
            try:
                conversation = SourceConversation(
                    source_id=raw.get("conversation_id") or raw["id"],
                    title=str(raw.get("title") or ""), started_at=read_time(raw["create_time"]),
                    messages=self._thread(raw),
                )
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                self.skipped += 1
                logger.warning("Skipped a conversation: %s", type(exc).__name__)
                continue
            yield conversation

    def _thread(self, raw: dict) -> list[SourceMessage]:
        """Follow the parents back from the current node."""
        nodes = dict(raw["mapping"])
        at, thread = raw["current_node"], []
        while at in nodes:
            node = nodes.pop(at)
            thread.append(node.get("message"))
            at = node.get("parent")
        found: list[SourceMessage] = []
        for message in reversed(thread):
            if not message:
                continue  # the root of the tree
            try:
                role = message["author"]["role"]
                is_hidden = (message.get("metadata") or {}).get(
                    "is_visually_hidden_from_conversation"
                )
                # An assistant message to anyone but "all" is a tool call.
                if role not in ("user", "assistant") or is_hidden or (
                    message.get("recipient", "all") != "all"
                ):
                    continue
                found.append(SourceMessage(
                    message["id"], role, _text_of(message), read_time(message["create_time"])
                ))
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                self.skipped += 1
                logger.warning("Skipped a message: %s", type(exc).__name__)
        return found
