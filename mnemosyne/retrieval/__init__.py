"""Retrieval scoring and fusion for Mnemosyne Phase 3."""

from mnemosyne.retrieval.retriever import Retriever


def create_retriever(
    sqlite_store,
    zvec_store,
    embedder,
    colbert_reranker=None,
    qvalue_tracker=None,
    agent_topic_tracker=None,
    enable_antisycophancy: bool = True,
) -> Retriever:
    """Factory to create a Retriever wired to the given stores."""
    return Retriever(
        sqlite_store,
        zvec_store,
        embedder,
        colbert_reranker=colbert_reranker,
        qvalue_tracker=qvalue_tracker,
        agent_topic_tracker=agent_topic_tracker,
        enable_antisycophancy=enable_antisycophancy,
    )
