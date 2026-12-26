"""Zvec vector store for HNSW-based similarity search."""

import logging
import os
import shutil
import threading
from collections.abc import Collection, Iterator
from contextlib import contextmanager

import zvec

from mnemosyne.config import EMBEDDING_DIM, ZVEC_COLLECTION_DIR, ZVEC_COLLECTION_NAME

logger = logging.getLogger(__name__)

_MAX_WRITE_BATCH = 1024  # Zvec raises above this


class ZvecStore:
    """Manages one Zvec collection of embeddings.

    Searches run side by side, and every write runs alone. Zvec 0.9.0 locks up for good
    when a collection is searched from several threads while it is written or optimized.
    """

    def __init__(
        self,
        data_dir: str,
        directory: str = ZVEC_COLLECTION_DIR,
        name: str = ZVEC_COLLECTION_NAME,
    ) -> None:
        """Open or create a collection in data_dir, by default the one for notes."""
        self._path = os.path.join(data_dir, directory)
        self._gate = threading.Condition()
        self._readers = 0
        self._is_writing = False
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

    @contextmanager
    def _reading(self) -> Iterator[zvec.Collection]:
        """Lend the collection to a call that only reads. Waits while another writes."""
        with self._gate:
            self._gate.wait_for(lambda: not self._is_writing)
            self._readers += 1
        try:
            yield self._collection
        finally:
            with self._gate:
                self._readers -= 1
                self._gate.notify_all()

    @contextmanager
    def _writing(self) -> Iterator[zvec.Collection]:
        """Lend the collection to a call that changes it, once nobody else uses it.

        Whoever wants to read from then on waits, so that searches cannot hold it up.
        """
        with self._gate:
            self._gate.wait_for(lambda: not self._is_writing)
            self._is_writing = True
            self._gate.wait_for(lambda: self._readers == 0)
        try:
            yield self._collection
        finally:
            with self._gate:
                self._is_writing = False
                self._gate.notify_all()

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
        with self._writing() as current:
            ids = list(keep)
            stored = current.fetch(ids) if ids else {}
            shutil.rmtree(fresh, ignore_errors=True)
            collection = zvec.create_and_open(path=fresh, schema=self._schema)
            try:
                _write(collection, [(i, doc.vector("embedding")) for i, doc in stored.items()])
            finally:
                collection.close()
            current.close()
            try:
                os.rename(self._path, old)
                os.rename(fresh, self._path)
            finally:
                self._settle_folders()
                self._collection = zvec.open(path=self._path)
            logger.info("Rebuilt %s with %d vectors", self._path, len(stored))

    def close(self) -> None:
        """Release the folder, so that it can be opened again at once."""
        with self._writing() as collection:
            collection.close()

    def insert(self, note_id: str, embedding: list[float]) -> None:
        """Store one embedding, replacing an older one with this ID."""
        self.insert_batch([(note_id, embedding)])

    def insert_batch(self, items: list[tuple[str, list[float]]]) -> None:
        """Store embeddings, replacing older ones, and rebuild the HNSW index.

        Raises:
            RuntimeError: If Zvec refuses one. It reports that in a status per
                document and raises nothing itself.
        """
        try:
            with self._writing() as collection:
                _write(collection, items)
            logger.debug("Stored %d vectors", len(items))
        except Exception:
            logger.exception("Failed to store %d vectors", len(items))
            raise

    def search(self, query_embedding: list[float], top_k: int = 20) -> list[dict]:
        """Search for nearest neighbors, returning list of {id, score} dicts."""
        try:
            with self._reading() as collection:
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
            with self._reading() as collection:
                docs = collection.fetch(note_ids)
            return {nid: list(doc.vector("embedding")) for nid, doc in docs.items()}
        except Exception:
            logger.exception("Fetching %d vectors failed", len(note_ids))
            return {}

    def delete(self, note_id: str) -> None:
        """Delete a document from the collection."""
        try:
            with self._writing() as collection:
                collection.delete(ids=note_id)
            logger.debug("Deleted note %s from vector store", note_id)
        except Exception:
            logger.exception("Failed to delete note %s", note_id)
            raise

    def optimize(self) -> None:
        """Rebuild the HNSW index."""
        with self._writing() as collection:
            collection.optimize()

    def stats(self) -> dict:
        """Return collection info."""
        try:
            with self._reading() as collection:
                info = collection.info()
            return {"path": self._path, "info": str(info)}
        except Exception:
            logger.exception("Failed to get collection stats")
            return {"path": self._path, "info": "unavailable"}


def _write(collection: zvec.Collection, items: list[tuple[str, list[float]]]) -> None:
    """Store embeddings in a collection and build its index.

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
    collection.optimize()
