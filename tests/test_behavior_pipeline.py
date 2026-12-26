"""From stored conversations to what an agent is told, and back out again."""

from datetime import UTC, datetime, timedelta

from mnemosyne.dreamer import create_dreamer
from tests.fakes import FakeDreamer
from tests.test_behavior_context import api, peer  # noqa: F401  (fixtures)

LESSON = "The user prefers short, direct answers"


def _review(payload: dict) -> dict:
    """See a complaint about the length in every conversation."""
    context = "coding" if "script" in payload["messages"][0]["text"] else "planning"
    return {"observations": [{
        "valence": "mistake", "about": "delivery", "agent_was_right": False, "context": context,
        "trigger": "User asked a quick question", "behavior": "Gave a long answer",
        "reaction": "User wants it short", "lesson": "Keep answers to quick questions short",
        "confirmation": "explicit_feedback", "behavior_message": 2,
        "behavior_quote": "There are many things", "reaction_message": 3,
        "reaction_quote": "way too long", "signals": [], "rule_quote": None,
    }]}


def _distil(payload: dict) -> dict:
    """Conclude the same whatever is known or dismissed, as a careless model would."""
    return {"updates": [], "new": [{
        "lesson": LESSON, "trigger": None, "scope": "universal",
        "evidence": [m["id"] for m in payload["moments"]], "hides_problems": False,
    }]}


async def test_reactions_become_a_guideline_and_a_dismissed_one_stays_gone(api, peer):  # noqa: F811
    async def _talk(first: str, days_ago: float) -> str:
        at = datetime.now(UTC) - timedelta(days=days_ago)
        session = await api.start_session(peer, created_at=at.isoformat())
        for i, (role, text) in enumerate((
            ("user", first), ("assistant", "There are many things to consider here."),
            ("user", "That is way too long."),
        )):
            await api.add_message(session.id, peer, role, text,
                                  created_at=(at + timedelta(minutes=i)).isoformat())
        return session.id

    dreamer = FakeDreamer(reviews=_review, distils=_distil)
    api._dreamer = create_dreamer(
        api._sqlite, api._embedder, api._zvec, dreamer, None, note_writer=api._writer)
    talks = [await _talk(q, d) for q, d in (
        ("How do I run the script?", 3), ("Which train to Ghent?", 2), ("What to pack?", 1))]
    result = await api.run_dreamer_cycle(peer)
    assert (result.sessions_reviewed, result.behaviors_recorded, result.guidelines) == (3, 3, 1)

    guideline, = await api.get_guidelines(peer)
    assert (guideline.text, guideline.sessions, guideline.contexts) == (LESSON, 3, ["coding", "planning"])
    assert LESSON in (await api.get_context("pack a bag", peer)).system_block

    await api.dismiss_behavior(peer, guideline.inference_id)
    found = await api.get_context("User asked a quick question", peer)
    assert LESSON not in found.system_block and found.behaviors == []

    await _talk("How do I stop the script?", 0.5)
    await _talk("Which bus?", 0.4)
    assert (await api.run_dreamer_cycle(peer)).guidelines == 0
    assert await api.get_guidelines(peer) == []

    # Forgetting one of them takes the text along. The other reactions must not lead back.
    async def _forget(session_id: str) -> None:
        preview = await api.preview_forget(peer, session_id=session_id)
        await api.forget(peer, session_id=session_id, confirm_code=preview.confirm_code)

    await _forget(talks[0])
    assert await api._behavior.inferences(peer) == []
    result = await api.run_dreamer_cycle(peer)
    assert (result.guidelines, result.inferences_created) == (0, 0)
