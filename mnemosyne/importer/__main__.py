"""python3 -m mnemosyne.importer EXPORT --source claude --timezone America/Los_Angeles"""

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from mnemosyne.config import (
    DEFAULT_DATA_DIR,
    IMPORT_SOURCES,
    SQLITE_DB_NAME,
    TIMEZONE_ENV,
    WEB_PEER_NAME,
)
from mnemosyne.db.migrations import SchemaVersionError
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.importer.runner import ImportReport, ImportRunner
from mnemosyne.importer.source import UnreadableExport


def _timezone(name: str) -> str:
    """Return a timezone name that this system knows."""
    try:
        return ZoneInfo(name).key
    except (ValueError, OSError, ZoneInfoNotFoundError):
        raise argparse.ArgumentTypeError(f"unknown timezone {name!r}, such as Europe/Oslo")


def _limit(text: str) -> int:
    """Return a number of conversations."""
    if not text.isdigit() or int(text) == 0:
        raise argparse.ArgumentTypeError("must be a whole number above 0")
    return int(text)


def _arguments(given: list[str] | None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        prog="python3 -m mnemosyne.importer",
        description="Import chat history. The web app may run meanwhile: its worker turns "
                    "the messages into memories, live messages first.",
    )
    parser.add_argument("export", type=Path, help="a .zip, a folder, or a .json or .jsonl file")
    parser.add_argument("--source", choices=IMPORT_SOURCES, help="by default found out from the file")
    parser.add_argument("--timezone", type=_timezone, default=os.environ.get(TIMEZONE_ENV) or None,
                        help="where you were, for words like 'tomorrow' (default: UTC)")
    parser.add_argument("--dry-run", action="store_true", help="only count, write nothing")
    parser.add_argument("--limit", type=_limit, metavar="N", help="only the newest N conversations")
    parser.add_argument("--peer", default=WEB_PEER_NAME,
                        help="whose memory it is; the web app shows only %(default)r")
    parser.add_argument("--data-dir", type=Path,
                        default=os.environ.get("MNEMOSYNE_DATA_DIR", DEFAULT_DATA_DIR))
    return parser.parse_args(given)


async def _run(args: argparse.Namespace) -> ImportReport:
    """Open the database, unless this is a dry run, and import."""
    if args.dry_run:
        return await ImportRunner(None, args.timezone).run(
            args.export, args.source, "", args.limit, dry_run=True
        )
    args.data_dir.mkdir(parents=True, exist_ok=True)
    store = SQLiteStore(str(args.data_dir / SQLITE_DB_NAME))
    await store.initialize()
    try:
        peer = next((p for p in await store.list_peers() if p.name == args.peer), None)
        peer = peer or await store.create_peer(args.peer)
        return await ImportRunner(store, args.timezone).run(
            args.export, args.source, peer.id, args.limit
        )
    finally:
        await store.close()


def main(given: list[str] | None = None) -> int:
    """Run the command. Returns the exit code."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    args = _arguments(given)
    try:
        report = asyncio.run(_run(args))
    except (UnreadableExport, SchemaVersionError) as exc:
        print(f"Nothing was imported. {exc}", file=sys.stderr)
        return 1
    print(report)
    if not args.dry_run:
        print(f"Stored in {args.data_dir / SQLITE_DB_NAME}. The web app's worker does the rest.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
