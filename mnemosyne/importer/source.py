"""What every adapter makes of an export, and how export files are found and opened."""

import io
import json
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fnmatch import fnmatch
from pathlib import Path
from typing import IO, Protocol

from mnemosyne.utils.timestamps import to_timestamp

_FILES = "conversations*.json"
_ARCHIVES = "conversations*.zip"
_PEEK_CHARS = 1_000_000


class UnreadableExport(ValueError):
    """The path holds no export of the expected kind."""


@dataclass(frozen=True)
class SourceMessage:
    """One message, with only what was typed or answered."""

    source_id: str
    role: str        # "user" or "assistant"
    content: str     # "" if there was only a file, a tool or hidden thinking
    created_at: str  # as the database stores it


@dataclass(frozen=True)
class SourceConversation:
    """One conversation in the version the user ended on, oldest message first."""

    source_id: str
    title: str
    started_at: str
    messages: list[SourceMessage] = field(default_factory=list)


class SourceAdapter(Protocol):
    """Reads one kind of export. Never touches the database."""

    skipped: int  # records of the last parse() that made no sense

    def detect(self, path: Path) -> bool:
        """Whether the path looks like an export of this kind."""

    def parse(self, path: Path) -> Iterator[SourceConversation]:
        """Yield the conversations. A record that makes no sense is skipped and counted."""


def read_time(value: object) -> str:
    """Return an ISO time or Unix seconds as the database stores it.

    There is no default. A message dated by the import would look like news.

    Raises:
        ValueError: If it is neither.
    """
    if isinstance(value, bool) or not isinstance(value, (str, int, float)) or not value:
        raise ValueError(f"no time: {type(value).__name__}")
    if isinstance(value, str):
        return to_timestamp(value)
    try:
        return to_timestamp(datetime.fromtimestamp(value, UTC))
    except (OverflowError, OSError) as exc:
        raise ValueError("no time: out of range") from exc


def _open_files(path: Path) -> Iterator[IO[bytes]]:
    """Open every conversations file in a folder, in an archive, or the file itself."""
    if path.is_dir():
        for found in sorted([*path.glob(_FILES), *path.glob(_ARCHIVES)]):
            yield from _open_files(found)
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if fnmatch(Path(name).name, _FILES):
                    with archive.open(name) as file:
                        yield file
    elif path.is_file():
        with path.open("rb") as file:
            yield file


def begins_with_key(path: Path, key: str) -> bool:
    """Whether a key stands near the start of the first conversations file."""
    for file in _open_files(path):
        start = io.TextIOWrapper(file, encoding="utf-8", errors="replace").read(_PEEK_CHARS)
        return start.lstrip().startswith(("[", "{")) and f'"{key}"' in start
    return False


def read_conversations(path: Path) -> Iterator[object]:
    """Yield the raw conversations of every file, one file in memory at a time.

    Raises:
        UnreadableExport: If a file is no JSON list.
    """
    for file in _open_files(path):
        try:
            conversations = json.load(file)
        except ValueError as exc:
            raise UnreadableExport(f"A conversations file is not valid JSON: {exc}") from exc
        if not isinstance(conversations, list):
            raise UnreadableExport("A conversations file holds no list of conversations")
        # Each is let go once it is read: tool results make up most of an export.
        conversations.reverse()
        while conversations:
            yield conversations.pop()
