"""Dreamer — background processing for Mnemosyne."""

from mnemosyne.dreamer.backend import create_dreamer_backend
from mnemosyne.dreamer.chat_client import ChatBatchClient
from mnemosyne.dreamer.dedup import DedupProcessor, DedupResult
from mnemosyne.dreamer.gemini_client import (
    GeminiBatchError,
    GeminiClient,
    GeminiError,
    GeminiTimeoutError,
)
from mnemosyne.dreamer.orchestrator import CycleResult, DreamerOrchestrator
from mnemosyne.dreamer.processor import DreamerProcessor
from mnemosyne.dreamer.task_builder import (
    build_behavior_check_requests,
    build_distill_requests,
    build_link_requests,
    build_match_requests,
    build_relation_requests,
    build_review_requests,
    build_statement_requests,
    build_verify_requests,
)

__all__ = [
    "ChatBatchClient",
    "CycleResult",
    "DedupProcessor",
    "DedupResult",
    "DreamerOrchestrator",
    "DreamerProcessor",
    "GeminiBatchError",
    "GeminiClient",
    "GeminiError",
    "GeminiTimeoutError",
    "build_behavior_check_requests",
    "build_distill_requests",
    "build_link_requests",
    "build_match_requests",
    "build_relation_requests",
    "build_review_requests",
    "build_statement_requests",
    "build_verify_requests",
    "create_dreamer",
    "create_dreamer_backend",
]


def create_dreamer(
    db, embedder, zvec, gemini_client, deriver, note_writer=None, small_client=None
) -> DreamerOrchestrator:
    """Factory to create a DreamerOrchestrator with all dependencies."""
    return DreamerOrchestrator(
        db=db,
        embedder=embedder,
        zvec=zvec,
        gemini_client=gemini_client,
        deriver=deriver,
        note_writer=note_writer,
        small_client=small_client,
    )
