"""Refinement layer: MemRL Q-values, feedback, correction, routing, MemR3,
anti-sycophancy guards."""

from mnemosyne.refinement.antisycophancy import (
    AgentTopicTracker,
    Topic,
    apply_epsilon_exploration,
    enforce_topic_diversity,
    generate_antisycophancy_prompt,
)
from mnemosyne.refinement.correction import CorrectionCandidate, CorrectionHandler
from mnemosyne.refinement.feedback import FeedbackProcessor
from mnemosyne.refinement.qvalue import QValueTracker
from mnemosyne.refinement.reflective import ReflectiveRetriever
from mnemosyne.refinement.router import RetrievalRouter


def create_qvalue_tracker(db) -> QValueTracker:
    """Factory to create a QValueTracker wired to the given store."""
    return QValueTracker(db)


def create_feedback_processor(
    db, qvalue_tracker, embedder, zvec, colbert_reranker=None
) -> FeedbackProcessor:
    """Factory to create a FeedbackProcessor with all dependencies."""
    return FeedbackProcessor(
        db=db, qvalue_tracker=qvalue_tracker, embedder=embedder, zvec=zvec,
        colbert_reranker=colbert_reranker,
    )


def create_correction_handler(
    db, embedder, zvec, feedback_processor
) -> CorrectionHandler:
    """Factory to create a CorrectionHandler with all dependencies."""
    return CorrectionHandler(
        db=db, embedder=embedder, zvec=zvec, feedback_processor=feedback_processor
    )


def create_agent_topic_tracker(db) -> AgentTopicTracker:
    """Factory to create an AgentTopicTracker wired to the given store."""
    return AgentTopicTracker(db)


def create_router(embedder=None, zvec=None) -> RetrievalRouter:
    """Factory to create a RetrievalRouter, optionally with an embedder and vectors."""
    return RetrievalRouter(embedder=embedder, zvec=zvec)


def create_reflective_retriever(
    retriever, router=None, deriver_client=None, embedder=None
) -> ReflectiveRetriever:
    """Factory to create a ReflectiveRetriever, building a router if none is given."""
    return ReflectiveRetriever(
        retriever=retriever,
        router=router if router is not None else create_router(embedder),
        deriver_client=deriver_client,
        embedder=embedder,
    )


__all__ = [
    "AgentTopicTracker",
    "CorrectionCandidate",
    "CorrectionHandler",
    "FeedbackProcessor",
    "QValueTracker",
    "ReflectiveRetriever",
    "RetrievalRouter",
    "Topic",
    "apply_epsilon_exploration",
    "create_agent_topic_tracker",
    "create_correction_handler",
    "create_feedback_processor",
    "create_qvalue_tracker",
    "create_reflective_retriever",
    "create_router",
    "enforce_topic_diversity",
    "generate_antisycophancy_prompt",
]
