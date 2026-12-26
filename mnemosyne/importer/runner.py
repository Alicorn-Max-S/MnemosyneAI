"""Writes conversations with their tasks. The web app's worker does everything else.

Only SQLiteStore is opened here, never MemoryAPI or Zvec: one process has the Zvec folder,
and that is the app. Retrying, resuming and waiting for a provider is the queue's work.
"""

import logging
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

from mnemosyne.config import (
    BEHAVIOR_REVIEW_MAX_AGE_DAYS,
    CONTEXT_TURN_MAX_CHARS,
    EXTRACT_MAX_CHARS,
    IMPORT_TASK_PRIORITY,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.importer.chatgpt_export import ChatGPTAdapter
from mnemosyne.importer.claude_export import ClaudeAdapter
from mnemosyne.importer.jsonl import JsonlAdapter
from mnemosyne.importer.source import (
    SourceAdapter,
    SourceConversation,
    SourceMessage,
    UnreadableExport,
)
from mnemosyne.pipeline.deriver import EXTRACT_SYSTEM_PROMPT, SCORE_SYSTEM_PROMPT
from mnemosyne.pipeline.intake import ingest_message
from mnemosyne.utils.timestamps import to_timestamp

logger = logging.getLogger(__name__)

ADAPTERS: dict[str, type[SourceAdapter]] = {
    "claude": ClaudeAdapter, "chatgpt": ChatGPTAdapter, "jsonl": JsonlAdapter,
}
_CHARS_PER_TOKEN = 4.0
_PRECEDING_TURNS = 2


@dataclass
class ImportReport:
    """What an import found and wrote. Holds counts only, never what was said."""

    source: str
    is_dry_run: bool = False
    # What the export holds
    found: int = 0
    skipped_records: int = 0        # made no sense to the adapter
    # Of the conversations chosen
    conversations: int = 0          # written, or for a dry run: to write
    continued: int = 0              # known, and got new messages
    unchanged: int = 0              # known, with nothing new
    forgotten: int = 0              # the user had them forgotten
    without_user_text: int = 0
    # Of the messages in those
    messages: Counter[str] = field(default_factory=Counter)  # by role
    empty_messages: int = 0         # only a file, a tool or thinking
    outdated_messages: int = 0      # stored earlier, and edited in the export since
    user_chars: int = 0
    first: str | None = None
    last: str | None = None
    # What the worker will have to do
    requests: int = 0
    input_tokens: int = 0
    reviewable: int = 0

    def count(self, message: SourceMessage, before: list[SourceMessage]) -> None:
        """Add a message, and what it costs to extract and score."""
        self.messages[message.role] += 1
        self.first = min(self.first or message.created_at, message.created_at)
        self.last = max(self.last or message.created_at, message.created_at)
        if message.role == "user":
            self.user_chars += len(message.content)
            read = min(len(message.content), EXTRACT_MAX_CHARS) + sum(
                min(len(m.content), CONTEXT_TURN_MAX_CHARS) for m in before
            )
            prompts = len(EXTRACT_SYSTEM_PROMPT) + len(SCORE_SYSTEM_PROMPT)
            self.requests += 2
            self.input_tokens += round((prompts + 2 * read) / _CHARS_PER_TOKEN)

    def __str__(self) -> str:
        """Return the report as lines of text."""
        def _row(name: str, value: object) -> str:
            return f"  {name:<44}{value:>12,}" if isinstance(value, int) else f"  {name:<44}{value:>12}"

        doing = "to import" if self.is_dry_run else "imported"
        lines = [
            f"{'Dry run, nothing was written' if self.is_dry_run else 'Import'} ({self.source})",
            _row("conversations in the export", self.found),
            _row(f"conversations {doing}", self.conversations),
        ]
        lines += [_row(name, value) for name, value in (
            ("known conversations with new messages", self.continued),
            ("known conversations with nothing new", self.unchanged),
            ("forgotten by you, left out", self.forgotten),
            ("without anything you wrote, left out", self.without_user_text),
            ("records that could not be read", self.skipped_records),
        ) if value]
        lines += [
            _row(f"your messages {doing}", self.messages["user"]),
            _row("  characters in them", self.user_chars),
            _row(f"assistant messages {doing}", self.messages["assistant"]),
            _row("messages without text, left out", self.empty_messages),
        ]
        if self.outdated_messages:
            lines.append(_row("stored before and edited since, kept", self.outdated_messages))
        if self.first and self.last:
            lines += [_row("from", self.first[:10]), _row("to", self.last[:10])]
        lines += [
            _row("model calls to extract and score", self.requests),
            _row("  input tokens for them, roughly", self.input_tokens),
            _row(f"conversations of the last {BEHAVIOR_REVIEW_MAX_AGE_DAYS} days to review", self.reviewable),
        ]
        return "\n".join(lines)


def find_adapter(path: Path, source: str | None = None) -> tuple[str, SourceAdapter]:
    """Return the adapter for an export, by name or by looking at the file.

    Raises:
        UnreadableExport: If the path holds no such export.
    """
    if not path.exists():
        raise UnreadableExport(f"There is no file or folder {path}")
    for name, kind in ADAPTERS.items():
        if source in (None, name) and (adapter := kind()).detect(path):
            return name, adapter
    raise UnreadableExport(
        f"{path} does not look like an export from {source or ' or '.join(ADAPTERS)}"
    )


class ImportRunner:
    """Copies conversations from an export into the store."""

    def __init__(self, db: SQLiteStore | None, timezone: str | None = None) -> None:
        """Initialize with the store, which a dry run does not need.

        `timezone` is where the user was, such as "Europe/Oslo". Without it "tomorrow" in
        a message is worked out in MNEMOSYNE_TIMEZONE or UTC.
        """
        self._db = db
        self._timezone = timezone

    async def run(
        self, path: str | Path, source: str | None, peer_id: str, limit: int | None = None,
        dry_run: bool = False,
    ) -> ImportReport:
        """Import the newest `limit` conversations, or all, oldest first.

        Each conversation is written with its tasks or not at all. What is stored already
        is skipped, so a run that was cut off is simply repeated.

        Raises:
            UnreadableExport: If the path holds no export of this kind.
        """
        name, adapter = find_adapter(Path(path), source)
        report = ImportReport(name, is_dry_run=dry_run)
        # On equal times the ID decides, so that --limit takes the same ones each time.
        found = sorted(adapter.parse(Path(path)), key=lambda c: (c.started_at, c.source_id))
        report.found, report.skipped_records = len(found), adapter.skipped
        for conversation in found[-limit:] if limit else found:
            said = [m for m in conversation.messages if m.content]
            report.empty_messages += len(conversation.messages) - len(said)
            if not any(m.role == "user" for m in said):
                report.without_user_text += 1
            elif dry_run:
                self._count(report, said, said)
                report.conversations += 1
            else:
                await self._write(peer_id, name, conversation, said, report)
        return report

    async def _write(
        self, peer_id: str, source: str, conversation: SourceConversation,
        said: list[SourceMessage], report: ImportReport,
    ) -> None:
        """Store what is new of one conversation, with its tasks, in one transaction."""
        db = self._db
        async with db.transaction():
            # In here, so that it cannot be forgotten between the look and the write.
            if await db.is_forgotten(peer_id, source, conversation.source_id):
                report.forgotten += 1
                return
            ids = [m.source_id for m in said]
            known = await db.get_imported_ids(peer_id, source, ids)
            new = [m for m in said if m.source_id not in known]
            session = await db.find_imported(peer_id, source, conversation.source_id)
            if session is not None:
                stored = {m.source_id for m in await db.get_messages(session.id)}
                report.outdated_messages += len(stored - set(ids))
            if not new:
                report.unchanged += 1
                return
            if session is None:
                session = await db.create_session(
                    peer_id, created_at=conversation.started_at, source=source,
                    source_id=conversation.source_id,
                    # For a preview to name it by. Mostly a model wrote it.
                    metadata={"title": conversation.title} if conversation.title else None,
                )
                report.conversations += 1
            else:
                report.continued += 1
            for message in new:
                await ingest_message(
                    session.id, peer_id, message.role, message.content, db,
                    created_at=message.created_at, timezone=self._timezone,
                    priority=IMPORT_TASK_PRIORITY, source=source, source_id=message.source_id,
                )
            await db.end_session(
                session.id, session.summary, ended_at=max(m.created_at for m in said)
            )
        self._count(report, said, new)

    def _count(
        self, report: ImportReport, said: list[SourceMessage], new: Iterable[SourceMessage]
    ) -> None:
        """Add the messages of one conversation to the report."""
        place = {m.source_id: i for i, m in enumerate(said)}
        for message in new:
            at = place[message.source_id]
            report.count(message, said[max(at - _PRECEDING_TURNS, 0):at])
        roles = Counter(m.role for m in said)
        since = to_timestamp(datetime.now(UTC) - timedelta(days=BEHAVIOR_REVIEW_MAX_AGE_DAYS))
        report.reviewable += (
            roles["assistant"] >= 1 and roles["user"] >= 2
            and max(m.created_at for m in said) >= since
        )
