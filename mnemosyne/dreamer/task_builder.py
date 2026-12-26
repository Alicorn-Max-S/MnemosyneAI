"""Builds Dreamer batch request payloads from post-dedup notes."""

import json
import logging

from mnemosyne.config import (
    DREAMER_LINK_TEMPERATURE,
    DREAMER_PATTERN_TEMPERATURE,
    DREAMER_PROFILE_TEMPERATURE,
    DREAMER_RELATION_TEMPERATURE,
    LINK_NOTES_PER_REQUEST,
    RELATION_PAIRS_PER_REQUEST,
    THINKING_MINIMAL,
)
from mnemosyne.dreamer.prompts import (
    LINK_GENERATION_PROMPT,
    PATTERN_DETECTION_PROMPT,
    PROFILE_UPDATE_PROMPT,
    RELATION_PROMPT,
)
from mnemosyne.dreamer.relations import Pair
from mnemosyne.models import Link, Note, Session

logger = logging.getLogger(__name__)


def _build_request(user_text: str, system_prompt: str, temperature: float) -> dict:
    """Build a single Gemini batch request dict.

    Args:
        user_text: The user message content.
        system_prompt: The system instruction text.
        temperature: Generation temperature.

    Returns:
        A request dict in the google-genai SDK's inline request format, where
        everything but the contents belongs under ``config``. ChatBatchClient
        accepts the same format.
    """
    return {
        "contents": [{"parts": [{"text": user_text}], "role": "user"}],
        "config": {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "temperature": temperature,
            "response_mime_type": "application/json",
        },
    }


def build_link_requests(notes: list[Note], existing_links: list[Link]) -> list[dict]:
    """Build batch requests for link generation.

    Groups notes into batches of ~20. Each request includes note IDs/content
    and existing links to avoid duplicates.

    Args:
        notes: Notes to analyze for potential links.
        existing_links: Already-created links to skip.

    Returns:
        List of request dicts for the batch API.
    """
    existing_pairs = {
        (link.source_note_id, link.target_note_id) for link in existing_links
    } | {
        (link.target_note_id, link.source_note_id) for link in existing_links
    }

    note_dicts = [
        {"id": n.id, "content": n.search_text, "keywords": n.keywords}
        for n in notes
    ]

    requests: list[dict] = []
    for i in range(0, len(note_dicts), LINK_NOTES_PER_REQUEST):
        batch = note_dicts[i : i + LINK_NOTES_PER_REQUEST]
        batch_ids = {nd["id"] for nd in batch}

        relevant_existing = [
            [a, b] for a, b in existing_pairs
            if a in batch_ids or b in batch_ids
        ]

        user_text = json.dumps({
            "notes": batch,
            "existing_links_to_skip": relevant_existing,
        })
        requests.append(_build_request(user_text, LINK_GENERATION_PROMPT, DREAMER_LINK_TEMPERATURE))

    logger.info("Built %d link generation requests from %d notes", len(requests), len(notes))
    return requests


def build_pattern_requests(notes: list[Note], sessions: list[Session]) -> list[dict]:
    """Build batch requests for cross-session pattern detection.

    Groups notes by session and includes session metadata for context.

    Args:
        notes: Notes to analyze for patterns.
        sessions: Session objects providing metadata.

    Returns:
        List of request dicts for the batch API.
    """
    session_map = {s.id: s for s in sessions}

    groups: dict[str | None, list[dict]] = {}
    for note in notes:
        sid = note.session_id
        if sid not in groups:
            groups[sid] = []
        groups[sid].append({"id": note.id, "content": note.search_text})

    session_data: list[dict] = []
    for sid, note_list in groups.items():
        session_info: dict = {"session_id": sid, "notes": note_list}
        if sid and sid in session_map:
            s = session_map[sid]
            session_info["started_at"] = s.started_at
            if s.summary:
                session_info["summary"] = s.summary
        session_data.append(session_info)

    user_text = json.dumps({"sessions": session_data})
    requests = [_build_request(user_text, PATTERN_DETECTION_PROMPT, DREAMER_PATTERN_TEMPERATURE)]

    logger.info("Built %d pattern detection requests from %d notes across %d sessions",
                len(requests), len(notes), len(session_data))
    return requests


def build_relation_requests(pairs: list[Pair]) -> list[dict]:
    """Build requests that ask how the two notes of each pair relate.

    Each holds RELATION_PAIRS_PER_REQUEST pairs, numbered from 1. Comparing two short
    quotes needs no reasoning, and reasoning costs several times as much.

    Args:
        pairs: The pairs to ask about, in order.

    Returns:
        List of request dicts for the batch API.
    """
    requests = []
    for i in range(0, len(pairs), RELATION_PAIRS_PER_REQUEST):
        shown = [
            {"pair": n, "a": pair.older_text, "b": pair.newer_text}
            for n, pair in enumerate(pairs[i:i + RELATION_PAIRS_PER_REQUEST], start=1)
        ]
        request = _build_request(
            json.dumps({"pairs": shown}, ensure_ascii=False),
            RELATION_PROMPT, DREAMER_RELATION_TEMPERATURE,
        )
        request["config"]["thinking_config"] = {"thinking_level": THINKING_MINIMAL}
        requests.append(request)
    logger.info("Built %d relation requests from %d pairs", len(requests), len(pairs))
    return requests


def build_profile_request(
    permanent_notes: list[Note],
    current_profile: dict | None,
) -> dict:
    """Build a single batch request for profile generation/update.

    Args:
        permanent_notes: All permanent notes for the peer, used as input.
        current_profile: The current profile dict, or None if no profile exists.

    Returns:
        A single request dict for the batch API.
    """
    sorted_notes = sorted(permanent_notes, key=lambda n: n.importance, reverse=True)
    note_data = [
        {"id": n.id, "content": n.search_text, "importance": n.importance}
        for n in sorted_notes
    ]

    payload: dict = {"notes": note_data}
    if current_profile is not None:
        payload["current_profile"] = current_profile

    user_text = json.dumps(payload)
    logger.info("Built profile request from %d permanent notes", len(permanent_notes))
    return _build_request(user_text, PROFILE_UPDATE_PROMPT, DREAMER_PROFILE_TEMPERATURE)
