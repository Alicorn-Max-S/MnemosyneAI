"""Pipeline: Worker queue poller, Intake fast-path ingestion, and Deriver LLM extraction.

The parts are loaded when they are first asked for. The importer needs only the intake and
must not load Zvec, of which one process has the folder.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from mnemosyne.config import TASK_RETRY_DELAYS

if TYPE_CHECKING:
    from mnemosyne.db.sqlite_store import SQLiteStore
    from mnemosyne.pipeline.deriver import Deriver
    from mnemosyne.pipeline.worker import Worker
    from mnemosyne.vectors.embedder import Embedder
    from mnemosyne.vectors.zvec_store import ZvecStore

_HOMES = {
    "Deriver": "deriver", "NoteWriter": "note_writer", "Worker": "worker",
    "handle_derive": "handlers", "ingest_message": "intake",
}


def __getattr__(name: str) -> object:
    """Load one of the parts named in __all__."""
    if name not in _HOMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{_HOMES[name]}"), name)


def create_worker(
    db: SQLiteStore,
    deriver: Deriver,
    embedder: Embedder,
    zvec: ZvecStore,
    linker=None,
    colbert_reranker=None,
    magma_graph=None,
    llm_slots: int = 1,
) -> Worker:
    """Create a Worker with the derive handler and retry delays wired up.

    `llm_slots` is how many messages it extracts at once.
    """
    from mnemosyne.pipeline.handlers import handle_derive
    from mnemosyne.pipeline.note_writer import NoteWriter
    from mnemosyne.pipeline.worker import Worker

    note_writer = NoteWriter(
        db, embedder, zvec,
        linker=linker, colbert_reranker=colbert_reranker, magma_graph=magma_graph,
    )

    async def _handle(task):
        await handle_derive(task, db, deriver, note_writer)
    return Worker(db, {"derive": _handle}, retry_delays=TASK_RETRY_DELAYS, llm_slots=llm_slots)


__all__ = ["Deriver", "NoteWriter", "Worker", "create_worker", "handle_derive", "ingest_message"]
