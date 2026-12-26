"""Intelligence layer: ColBERT reranking and A-MEM semantic linking."""

from mnemosyne.intelligence.linker import Linker
from mnemosyne.intelligence.reranker import ColBERTReranker


def create_linker(db, zvec, embedder) -> Linker:
    """Factory to create a Linker wired to the given stores."""
    return Linker(db=db, zvec=zvec, embedder=embedder)


def create_reranker() -> ColBERTReranker:
    """Factory to create a ColBERTReranker with default settings."""
    return ColBERTReranker()


__all__ = [
    "ColBERTReranker", "Linker",
    "create_linker", "create_reranker",
]
