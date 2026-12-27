"""Zvec vector store for HNSW-based similarity search."""

import glob
import logging
import os
import shutil
import threading
from collections.abc import Collection, Iterator
from contextlib import contextmanager

import zvec

from mnemosyne.config import (
    EMBEDDING_DIM,
    ZVEC_COLLECTION_DIR,
    ZVEC_COLLECTION_NAME,
    ZVEC_MAX_FILES,
    ZVEC_OPTIMIZE_EVERY,
)

logger = logging.getLogger(__name__)

_MAX_WRITE_BATCH = 1024  # Zvec raises above this


class ZvecStore:
    """Manages one Zvec collection of embeddings.

    One call at a time, over all collections: a search over several segments holds one of
    Arrow's threads while it waits for others, so Zvec 0.9.0 locks up for good when enough
    searches overlap, even without a write. Letting only as many overlap as there are threads
    is no way out, because a busy writer then keeps them waiting for as long as it writes.

    optimize() runs once per ZVEC_OPTIMIZE_EVERY vectors. Each call leaves a small file that
    Zvec never merges, as IDs only grow, and keeps open: after some 500 single writes the
    process ran out of file handles. Search finds a new vector without it, and so does the
    next process if this one is killed.
    """

    _lock = threading.Lock()  # one for every collection

    def __init__(
        self,
        data_dir: str,
        directory: str = ZVEC_COLLECTION_DIR,
        name: str = ZVEC_COLLECTION_NAME,
    ) -> None:
        """Open or create a collection in data_dir, by default the one for notes."""
        self._path = os.path.join(data_dir, directory)
        self._not_indexed = 0  # vectors since the last optimize()
        _allow_two_threads()
        self._settle_folders()
        self._schema = zvec.CollectionSchema(
            name=name,
            vectors=zvec.VectorSchema("embedding", zvec.DataType.VECTOR_FP32, EMBEDDING_DIM),
        )
        try:
            self._collection = zvec.open(path=self._path)
            logger.info("Opened existing Zvec collection at %s", self._path)
        except Exception:
            self._collection = zvec.create_and_open(path=self._path, schema=self._schema)
            logger.info("Created new Zvec collection at %s", self._path)
        files = glob.glob(os.path.join(self._path, "**", "*.sst"), recursive=True)
        if len(files) > ZVEC_MAX_FILES:
            logger.info("%s has %d files, writing it anew", self._path, len(files))
            self.rebuild([doc.id for doc in self._collection.iter_docs(include_vector=False)])

    @contextmanager
    def _alone(self) -> Iterator[zvec.Collection]:
        """Lend the collection to one call. Every call that touches it goes through here."""
        with self._lock:
            yield self._collection

    def _settle_folders(self) -> None:
        """Clean up after a rebuild() that was cut off, before the folder is opened.

        The folder is missing only between the two renames, when the new one is complete.
        """
        fresh, old = f"{self._path}.new", f"{self._path}.old"
        if not os.path.exists(self._path) and os.path.exists(old):
            os.rename(fresh if os.path.exists(fresh) else old, self._path)
        for leftover in (fresh, old):
            shutil.rmtree(leftover, ignore_errors=True)

    def rebuild(self, keep: Collection[str]) -> None:
        """Write the collection anew with only the given IDs, so that the rest is gone.

        Deleting alone does not do that: Zvec keeps a deleted vector in its files until
        about 30% of them are deleted, and a vector can be turned back into words. Takes
        about 1.5 s for 20,000 vectors. Searches and writes wait for that long.
        """
        fresh, old = f"{self._path}.new", f"{self._path}.old"
        with self._alone() as current:
            ids = list(keep)
            stored = current.fetch(ids) if ids else {}
            shutil.rmtree(fresh, ignore_errors=True)
            collection = zvec.create_and_open(path=fresh, schema=self._schema)
            try:
                _write(collection, [(i, doc.vector("embedding")) for i, doc in stored.items()])
                collection.optimize()
            finally:
                collection.close()
            current.close()
            try:
                os.rename(self._path, old)
                os.rename(fresh, self._path)
            finally:
                self._settle_folders()
                self._collection = zvec.open(path=self._path)
                self._not_indexed = 0
            logger.info("Rebuilt %s with %d vectors", self._path, len(stored))

    def close(self) -> None:
        """Release the folder, so that it can be opened again at once."""
        with self._alone() as collection:
            try:
                if self._not_indexed:
                    collection.optimize()
            finally:
                collection.close()

    def insert(self, note_id: str, embedding: list[float]) -> None:
        """Store one embedding, replacing an older one with this ID."""
        self.insert_batch([(note_id, embedding)])

    def insert_batch(self, items: list[tuple[str, list[float]]]) -> None:
        """Store embeddings, replacing older ones. Search finds them at once.

        Raises:
            RuntimeError: If Zvec refuses one. It reports that in a status per
                document and raises nothing itself.
        """
        try:
            with self._alone() as collection:
                _write(collection, items)
                self._not_indexed += len(items)
                if self._not_indexed >= ZVEC_OPTIMIZE_EVERY:
                    collection.optimize()
                    self._not_indexed = 0
            logger.debug("Stored %d vectors", len(items))
        except Exception:
            logger.exception("Failed to store %d vectors", len(items))
            raise

    def search(self, query_embedding: list[float], top_k: int = 20) -> list[dict]:
        """Search for nearest neighbors, returning list of {id, score} dicts."""
        try:
            with self._alone() as collection:
                results = collection.query(
                    zvec.VectorQuery("embedding", vector=query_embedding),
                    topk=top_k,
                )
            return [{"id": r.id, "score": r.score} for r in results]
        except Exception:
            logger.exception("Vector search failed")
            return []

    def fetch(self, note_ids: list[str]) -> dict[str, list[float]]:
        """Return the stored vectors by note ID. IDs without one are left out."""
        try:
            with self._alone() as collection:
                docs = collection.fetch(note_ids)
            return {nid: list(doc.vector("embedding")) for nid, doc in docs.items()}
        except Exception:
            logger.exception("Fetching %d vectors failed", len(note_ids))
            return {}

    def delete(self, note_id: str) -> None:
        """Delete a document from the collection."""
        try:
            with self._alone() as collection:
                collection.delete(ids=note_id)
            logger.debug("Deleted note %s from vector store", note_id)
        except Exception:
            logger.exception("Failed to delete note %s", note_id)
            raise

    def optimize(self) -> None:
        """Put every vector into the HNSW index. insert_batch() and close() see to it."""
        with self._alone() as collection:
            collection.optimize()
            self._not_indexed = 0

    def stats(self) -> dict:
        """Return collection info."""
        try:
            with self._alone() as collection:
                info = collection.info()
            return {"path": self._path, "info": str(info)}
        except Exception:
            logger.exception("Failed to get collection stats")
            return {"path": self._path, "info": "unavailable"}


def _allow_two_threads() -> None:
    """Make sure that Zvec's searches get two threads.

    A search over several segments keeps one of Arrow's threads waiting for another. With only
    one it waits forever. Arrow reads this variable at the first search, and nothing else sets
    the number inside Zvec.
    """
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if (os.environ.get("OMP_NUM_THREADS") or str(cores)) == "1":
        logger.warning("Zvec cannot search with one thread, setting OMP_NUM_THREADS=2")
        os.environ["OMP_NUM_THREADS"] = "2"


def _write(collection: zvec.Collection, items: list[tuple[str, list[float]]]) -> None:
    """Store embeddings in a collection.

    Raises:
        RuntimeError: If Zvec refuses one.
    """
    for i in range(0, len(items), _MAX_WRITE_BATCH):
        statuses = collection.upsert([
            zvec.Doc(id=doc_id, vectors={"embedding": embedding})
            for doc_id, embedding in items[i:i + _MAX_WRITE_BATCH]
        ])
        refused = [s for s in statuses if not s.ok()]
        if refused:
            raise RuntimeError(f"Zvec refused {len(refused)} vectors: {refused[0]}")
