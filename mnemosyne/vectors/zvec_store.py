"""Zvec vector store for HNSW-based similarity search."""

import logging
import os

import zvec

from mnemosyne.config import EMBEDDING_DIM, ZVEC_COLLECTION_DIR, ZVEC_COLLECTION_NAME

logger = logging.getLogger(__name__)

_MAX_WRITE_BATCH = 1024  # Zvec raises above this


class ZvecStore:
    """Manages one Zvec collection of embeddings."""

    def __init__(
        self,
        data_dir: str,
        directory: str = ZVEC_COLLECTION_DIR,
        name: str = ZVEC_COLLECTION_NAME,
    ) -> None:
        """Open or create a collection in data_dir, by default the one for notes."""
        self._path = os.path.join(data_dir, directory)
        schema = zvec.CollectionSchema(
            name=name,
            vectors=zvec.VectorSchema("embedding", zvec.DataType.VECTOR_FP32, EMBEDDING_DIM),
        )
        try:
            self._collection = zvec.open(path=self._path)
            logger.info("Opened existing Zvec collection at %s", self._path)
        except Exception:
            self._collection = zvec.create_and_open(path=self._path, schema=schema)
            logger.info("Created new Zvec collection at %s", self._path)

    def close(self) -> None:
        """Release the folder, so that it can be opened again at once."""
        self._collection.close()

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
            for i in range(0, len(items), _MAX_WRITE_BATCH):
                docs = [
                    zvec.Doc(id=doc_id, vectors={"embedding": embedding})
                    for doc_id, embedding in items[i:i + _MAX_WRITE_BATCH]
                ]
                statuses = self._collection.upsert(docs)
                refused = [s for s in statuses if not s.ok()]
                if refused:
                    raise RuntimeError(f"Zvec refused {len(refused)} vectors: {refused[0]}")
            self._collection.optimize()
            logger.debug("Stored %d vectors", len(items))
        except Exception:
            logger.exception("Failed to store %d vectors", len(items))
            raise

    def search(self, query_embedding: list[float], top_k: int = 20) -> list[dict]:
        """Search for nearest neighbors, returning list of {id, score} dicts."""
        try:
            results = self._collection.query(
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
            docs = self._collection.fetch(note_ids)
            return {nid: list(doc.vector("embedding")) for nid, doc in docs.items()}
        except Exception:
            logger.exception("Fetching %d vectors failed", len(note_ids))
            return {}

    def delete(self, note_id: str) -> None:
        """Delete a document from the collection."""
        try:
            self._collection.delete(ids=note_id)
            logger.debug("Deleted note %s from vector store", note_id)
        except Exception:
            logger.exception("Failed to delete note %s", note_id)
            raise

    def optimize(self) -> None:
        """Rebuild the HNSW index."""
        self._collection.optimize()

    def stats(self) -> dict:
        """Return collection info."""
        try:
            info = self._collection.info()
            return {"path": self._path, "info": str(info)}
        except Exception:
            logger.exception("Failed to get collection stats")
            return {"path": self._path, "info": "unavailable"}
