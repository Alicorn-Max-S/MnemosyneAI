"""Builds Dreamer batch request payloads from post-dedup notes."""

import json
import logging

from mnemosyne.behavior.prompts import (
    CHECK_PROMPT,
    DISTILL_PROMPT,
    MATCH_PROMPT,
    REACTION_CHECK_PROMPT,
    REVIEW_PROMPT,
)
from mnemosyne.config import (
    BEHAVIOR_CHECK_TEMPERATURE,
    BEHAVIOR_CHECKS_PER_REQUEST,
    BEHAVIOR_DISTILL_TEMPERATURE,
    BEHAVIOR_MATCH_TEMPERATURE,
    BEHAVIOR_REACTION_CHECK_TEMPERATURE,
    BEHAVIOR_REVIEW_TEMPERATURE,
    DREAMER_LINK_TEMPERATURE,
    DREAMER_MAX_OUTPUT_TOKENS,
    DREAMER_RELATION_TEMPERATURE,
    DREAMER_STATEMENT_TEMPERATURE,
    DREAMER_VERIFY_TEMPERATURE,
    LINK_NOTES_PER_REQUEST,
    RELATION_PAIRS_PER_REQUEST,
    THINKING_MINIMAL,
    VERIFY_CLAIMS_PER_REQUEST,
)
from mnemosyne.dreamer.prompts import (
    LINK_GENERATION_PROMPT,
    MISSED_LIMIT_PROMPT,
    RELATION_PROMPT,
    STATEMENT_PROMPT,
    VERIFY_PROMPT,
)
from mnemosyne.dreamer.relations import Pair
from mnemosyne.dreamer.statements import Group
from mnemosyne.models import Link, Note
from mnemosyne.utils.dates import today

logger = logging.getLogger(__name__)


def _build_request(
    user_text: str, system_prompt: str, temperature: float, reason: bool = True
) -> dict:
    """Build a single Gemini batch request dict.

    Args:
        user_text: The user message content.
        system_prompt: The system instruction text.
        temperature: Generation temperature.
        reason: Whether the model should think first. It costs several times as much.

    Returns:
        A request dict in the google-genai SDK's inline request format, where
        everything but the contents belongs under ``config``. ChatBatchClient
        accepts the same format.
    """
    request: dict = {
        "contents": [{"parts": [{"text": user_text}], "role": "user"}],
        "config": {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "temperature": temperature,
            "response_mime_type": "application/json",
        },
    }
    if not reason:
        request["config"]["thinking_config"] = {"thinking_level": THINKING_MINIMAL}
        request["config"]["max_output_tokens"] = DREAMER_MAX_OUTPUT_TOKENS
    return request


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
        requests.append(_build_request(
            user_text, LINK_GENERATION_PROMPT, DREAMER_LINK_TEMPERATURE, reason=False
        ))

    logger.info("Built %d link generation requests from %d notes", len(requests), len(notes))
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
        requests.append(_build_request(
            json.dumps({"pairs": shown}, ensure_ascii=False),
            RELATION_PROMPT, DREAMER_RELATION_TEMPERATURE, reason=False,
        ))
    logger.info("Built %d relation requests from %d pairs", len(requests), len(pairs))
    return requests


def build_statement_requests(groups: list[Group]) -> list[dict]:
    """Build a request per group of notes that asks what they say about the user.

    Reasoning is off: it found the same facts and took three times as long.
    """
    requests = []
    for group in groups:
        payload = {
            "today": today().isoformat(),
            "notes": group.shown,
            "statements": [
                {"id": label, "content": note.content} for label, note in group.statements.items()
            ],
        }
        if group.refused:
            payload["refused"] = group.refused
        requests.append(_build_request(
            json.dumps(payload, ensure_ascii=False),
            STATEMENT_PROMPT, DREAMER_STATEMENT_TEMPERATURE, reason=False,
        ))
    logger.info("Built %d statement requests", len(requests))
    return requests


def build_missed_limit_request(entries: list[dict]) -> dict:
    """Build the request that looks for limits in the notes of which nothing was made.

    Without the passages: a small model finds the limit of the sentence next to it there,
    which has a note and a statement of its own.
    """
    return _build_request(
        json.dumps({
            "today": today().isoformat(),
            "notes": [{k: v for k, v in e.items() if k not in ("new", "passage")} for e in entries],
        }, ensure_ascii=False),
        MISSED_LIMIT_PROMPT, DREAMER_VERIFY_TEMPERATURE, reason=False,
    )


def build_verify_requests(items: list[dict]) -> list[dict]:
    """Build requests that ask whether statements follow from their quotes.

    Each holds VERIFY_CLAIMS_PER_REQUEST items, numbered from 1. This one does reason:
    without it, second-hand and disputed claims passed as facts.
    """
    requests = []
    for i in range(0, len(items), VERIFY_CLAIMS_PER_REQUEST):
        shown = [
            {"n": n, **item}
            for n, item in enumerate(items[i:i + VERIFY_CLAIMS_PER_REQUEST], start=1)
        ]
        requests.append(_build_request(
            json.dumps({"today": today().isoformat(), "statements": shown}, ensure_ascii=False),
            VERIFY_PROMPT, DREAMER_VERIFY_TEMPERATURE,
        ))
    logger.info("Built %d verify requests for %d statements", len(requests), len(items))
    return requests


def build_review_requests(conversations: list[dict]) -> list[dict]:
    """Build a request per conversation, or part of one, that asks how the user took it.

    What is believed about the user already has no place here: the model would find it
    again. Reasoning is off: on 20 conversations it found no more that was right, and cost
    three times as much.
    """
    logger.info("Built %d review requests", len(conversations))
    return [
        _build_request(
            json.dumps(conversation, ensure_ascii=False),
            REVIEW_PROMPT, BEHAVIOR_REVIEW_TEMPERATURE, reason=False,
        )
        for conversation in conversations
    ]


def build_reaction_check_requests(payloads: list[dict]) -> list[dict]:
    """Build a request per conversation that asks whether its notes read the user right.

    Reasoning is off: with it the answers were no better, and cost five times as much.
    """
    logger.info("Built %d requests to check reactions", len(payloads))
    return [
        _build_request(
            json.dumps(payload, ensure_ascii=False),
            REACTION_CHECK_PROMPT, BEHAVIOR_REACTION_CHECK_TEMPERATURE, reason=False,
        )
        for payload in payloads
    ]


def build_match_requests(payloads: list[dict]) -> list[dict]:
    """Build a request per set of reactions that asks which known rules they are a case of."""
    logger.info("Built %d match requests", len(payloads))
    return [
        _build_request(
            json.dumps(payload, ensure_ascii=False),
            MATCH_PROMPT, BEHAVIOR_MATCH_TEMPERATURE, reason=False,
        )
        for payload in payloads
    ]


def build_distill_requests(payloads: list[dict]) -> list[dict]:
    """Build a request per set of reactions that asks what several of them share."""
    logger.info("Built %d distill requests", len(payloads))
    return [
        _build_request(
            json.dumps(payload, ensure_ascii=False),
            DISTILL_PROMPT, BEHAVIOR_DISTILL_TEMPERATURE, reason=False,
        )
        for payload in payloads
    ]


def build_behavior_check_requests(rules: list[dict]) -> list[dict]:
    """Build requests that ask whether rules about the user follow from their quotes.

    Each holds BEHAVIOR_CHECKS_PER_REQUEST rules, numbered from 1. This one does reason.
    """
    requests = []
    for i in range(0, len(rules), BEHAVIOR_CHECKS_PER_REQUEST):
        shown = [
            {"n": n, **rule}
            for n, rule in enumerate(rules[i:i + BEHAVIOR_CHECKS_PER_REQUEST], start=1)
        ]
        requests.append(_build_request(
            json.dumps({"rules": shown}, ensure_ascii=False),
            CHECK_PROMPT, BEHAVIOR_CHECK_TEMPERATURE,
        ))
    logger.info("Built %d requests to check %d rules", len(requests), len(rules))
    return requests
