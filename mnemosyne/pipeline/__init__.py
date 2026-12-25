"""Pipeline: Worker queue poller, Intake fast-path ingestion, and Deriver LLM extraction."""

from mnemosyne.config import TASK_RETRY_DELAYS
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.pipeline.deriver import Deriver
from mnemosyne.pipeline.handlers import handle_derive
from mnemosyne.pipeline.intake import ingest_message
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.pipeline.worker import Worker
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.zvec_store import ZvecStore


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
    note_writer = NoteWriter(
        db, embedder, zvec,
        linker=linker, colbert_reranker=colbert_reranker, magma_graph=magma_graph,
    )

    async def _handle(task):
        await handle_derive(task, db, deriver, note_writer)
    return Worker(db, {"derive": _handle}, retry_delays=TASK_RETRY_DELAYS, llm_slots=llm_slots)


__all__ = ["Deriver", "NoteWriter", "Worker", "create_worker", "handle_derive", "ingest_message"]
