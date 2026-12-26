"""Finished conversations are reviewed once, and nothing is stored that should not be."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from mnemosyne.behavior.reviewer import SessionReviewer
from mnemosyne.behavior.store import BehaviorStore
from mnemosyne.config import FORGOTTEN_CHAR
from mnemosyne.dreamer.chat_client import Refusal
from mnemosyne.dreamer.orchestrator import CycleResult, DreamerOrchestrator
from mnemosyne.models import BehavioralNote
from tests.fakes import HOLDS, FakeDreamer, FakeEmbedder, FakeZvec, all_hold

ASKED = "How do I run the script on my machine?"
ANSWER = "Sorry! Use `python script.py` for that."
REACTION = "That failed. It has to be python3 here."
BASE = [("user", ASKED), ("assistant", ANSWER), ("user", REACTION)]


def observation(answer: int = 2, reaction: int | None = 3, **changes: object) -> dict:
    """Return what a model says about BASE."""
    return {
        "valence": "mistake", "about": "delivery", "agent_was_right": False, "context": "coding",
        "trigger": "User asked how to run a script", "behavior": "Gave the command with python",
        "reaction": "User said it has to be python3", "lesson": "Use python3 in commands",
        "confirmation": "explicit_feedback", "behavior_message": answer,
        "behavior_quote": "python script.py", "reaction_message": reaction,
        "reaction_quote": "has to be python3", "signals": [], "rule_quote": None,
    } | changes


class World:
    """A peer with conversations, and a reviewer whose model is written in the test."""

    def __init__(self, store, peer_id: str) -> None:
        self.db, self.peer_id = store, peer_id
        self.behavior = BehaviorStore(store)
        self.reviewer = SessionReviewer(store, FakeEmbedder())
        self.payloads: list[dict] = []
        self.answers = lambda payload: {"observations": [observation()]}
        self.checked: list[dict] = []
        self.verdicts = all_hold

    async def say(self, session_id: str, turns, at: datetime) -> None:
        """Add messages, a minute apart."""
        for i, (role, text) in enumerate(turns):
            await self.db.add_message(
                session_id, self.peer_id, role, text,
                created_at=(at + timedelta(minutes=i)).isoformat(),
            )

    async def talk(self, turns=BASE, age=timedelta(days=2), ended=True, source=None) -> str:
        """Store a conversation that began this long ago."""
        at = datetime.now(UTC) - age
        session = await self.db.create_session(
            self.peer_id, created_at=at.isoformat(), source=source, source_id=source and str(at),
        )
        await self.say(session.id, turns, at)
        if ended:
            await self.db.end_session(session.id)
        return session.id

    async def send(self, payloads: list[dict]) -> list[dict | None]:
        """Answer what the reviewer shows."""
        self.payloads += payloads
        return [self.answers(p) for p in payloads]

    async def check(self, payloads: list[dict]) -> list[dict | None]:
        """Answer the second look at notes."""
        self.checked += payloads
        return [self.verdicts(p) for p in payloads]

    async def review(self):
        """Review everything that waits."""
        return await self.reviewer.review(await self.reviewer.waiting(self.peer_id), self.send, self.check)

    async def notes(self) -> list[BehavioralNote]:
        """Return what is stored."""
        return await self.behavior.list_notes(self.peer_id)


@pytest.fixture
async def world(store) -> World:
    """A person without any conversation yet."""
    return World(store, (await store.create_peer("me")).id)


# ── Which conversations ─────────────────────────────────────────────


@pytest.mark.parametrize(("options", "waits"), [
    ({}, True),
    ({"turns": BASE[:2]}, False),                        # one user message
    ({"turns": [BASE[0], BASE[2]]}, False),              # no answer, like the web app's
    ({"age": timedelta(days=179)}, True), ({"age": timedelta(days=181)}, False),
    ({"ended": False, "age": timedelta(hours=7)}, True),
    ({"ended": False, "age": timedelta(hours=5)}, False),
    ({"ended": True, "age": timedelta(hours=5)}, True),
    ({"turns": [*BASE[:2], ("user", f"It hurts {FORGOTTEN_CHAR * 5}")]}, False),
])
async def test_what_waits_for_a_review(world, options, waits):
    session_id = await world.talk(**options)
    assert await world.reviewer.waiting(world.peer_id) == ([session_id] if waits else [])
    assert await world.reviewer.waiting("somebody else") == []


async def test_the_latest_comes_first_and_a_later_message_reopens_an_ended_one(world):
    older, newer = await world.talk(age=timedelta(days=9)), await world.talk()
    assert await world.reviewer.waiting(world.peer_id) == [newer, older]
    await world.say(older, [("user", "Hello again")], datetime.now(UTC) + timedelta(minutes=1))
    assert await world.reviewer.waiting(world.peer_id) == [newer]  # it goes on


# ── What is stored ──────────────────────────────────────────────────


async def test_an_observation_is_stored_with_its_vector_and_nowhere_else(world):
    session_id = await world.talk()
    result = await world.review()
    assert (result.reviewed, result.recorded, result.dropped) == (1, 1, [])
    note, = await world.notes()
    messages = await world.db.get_messages(session_id)
    assert (note.kind, note.scope, note.status) == ("direct", "situational", "active")
    assert (note.behavior_message_id, note.source_message_id) == (messages[1].id, messages[2].id)
    assert note.created_at == messages[2].created_at and note.session_id == session_id
    db = world.db.connection
    row = await (await db.execute("SELECT embedding FROM behavioral_notes")).fetchone()
    expected = FakeEmbedder().embed_document(f"{note.trigger}. {note.lesson}")
    assert np.allclose(np.frombuffer(row["embedding"], dtype=np.float32), expected, atol=1e-6)
    for table in ("notes", "notes_fts", "links", "colbert_tokens", "task_queue"):
        assert (await (await db.execute(f"SELECT COUNT(*) FROM {table}")).fetchone())[0] == 0
    assert await world.behavior.list_notes("somebody else") == []


async def test_nothing_to_see_is_a_review_and_no_answer_is_none(world):
    session_id = await world.talk()
    for answer in (None, {}, {"observations": "none"}):
        world.answers = lambda payload, answer=answer: answer
        assert (await world.review()).failed_session_ids == [session_id]
    world.answers = lambda payload: {"observations": []}
    assert (await world.review()).reviewed == 1
    assert await world.reviewer.waiting(world.peer_id) == [] == await world.notes()


async def test_after_new_messages_only_their_reactions_count(world):
    long_ago = [("user" if i % 2 else "assistant", f"Something about number {i}") for i in range(1, 9)]
    session_id = await world.talk([*long_ago, *BASE])
    world.answers = lambda payload: {"observations": [observation(10, 11)]}
    await world.review()
    first, = await world.notes()

    more = [("assistant", "Then `python3 script.py`, sorry."), ("user", "Stop saying sorry all the time.")]
    await world.say(session_id, more, datetime.now(UTC) - timedelta(days=1))
    world.answers = lambda payload: {"observations": [
        observation(10, 11, lesson="Say python3"),  # the old one, in other words
        observation(12, 13, behavior_quote="python3 script.py, please"),
        observation(12, 13, behavior_quote="python3 script.py", reaction_quote="Stop saying sorry"),
    ]}
    result = await world.review()
    assert result.dropped_by_rule == {"already_reviewed": 1, "behavior_quote_missing": 1}
    old, new = await world.notes()
    assert old == first and new.reaction_quote.startswith("Stop saying sorry")
    shown = world.payloads[-1]["messages"]
    assert [m["n"] for m in shown] == list(range(6, 14))
    assert [m["n"] for m in shown if m.get("seen")] == list(range(6, 12))


async def test_a_long_conversation_is_split_and_each_reaction_found_once(world, monkeypatch):
    monkeypatch.setattr("mnemosyne.behavior.reviewer.BEHAVIOR_REVIEW_CHUNK_CHARS", 300)
    await world.talk(BASE * 5)
    world.answers = lambda payload: {"observations": [
        observation(m["n"] - 1, m["n"]) for m in payload["messages"] if m["text"] == REACTION
    ]}
    result = await world.review()
    assert len(world.payloads) > 1 and result.recorded == 5
    new = [m["n"] for p in world.payloads for m in p["messages"] if not m.get("seen")]
    assert new == list(range(1, 16))
    assert "already_reviewed" in result.dropped_by_rule


async def test_one_missing_part_leaves_the_whole_conversation_waiting(world, monkeypatch):
    monkeypatch.setattr("mnemosyne.behavior.reviewer.BEHAVIOR_REVIEW_CHUNK_CHARS", 300)
    session_id = await world.talk(BASE * 5)
    world.answers = lambda p: {"observations": []} if p["messages"][0]["n"] == 1 else None
    assert (await world.review()).failed_session_ids == [session_id]
    assert await world.reviewer.waiting(world.peer_id) == [session_id]


async def test_no_more_than_eight_of_one_conversation(world):
    await world.talk(BASE * 9)
    world.answers = lambda payload: {"observations": [
        observation(m["n"] - 1, m["n"]) for m in payload["messages"] if m["text"] == REACTION
    ]}
    result = await world.review()
    assert (result.recorded, result.dropped_by_rule) == (8, {"over_the_limit": 1})


async def test_long_texts_are_cut_but_quotes_are_found_in_all_of_them(world):
    middle = " It has to be python3 here. "
    await world.talk([BASE[0], ("assistant", "a " * 5000 + ANSWER + " b" * 5000),
                      ("user", "c " * 6000 + middle + " d" * 6000)])
    assert (await world.review()).recorded == 1
    _, answer, reaction = world.payloads[0]["messages"]
    assert len(answer["text"]) <= 8000 and len(reaction["text"]) <= 6000


# ── The second look ─────────────────────────────────────────────────


async def test_a_misread_note_goes_and_the_conversation_is_done(world):
    await world.talk()
    world.verdicts = lambda payload: {"checks": [HOLDS | {"n": 1, "is": "asks"}]}
    result = await world.review()
    assert (result.reviewed, result.recorded, result.dropped_by_rule) == (1, 0, {"no_reaction": 1})
    assert await world.reviewer.waiting(world.peer_id) == [] == await world.notes()


async def test_without_an_answer_to_the_second_look_it_waits(world):
    session_id = await world.talk()
    for answer in (None, {"checks": []}, {"checks": "yes"}):
        world.verdicts = lambda payload, answer=answer: answer
        assert (await world.review()).failed_session_ids == [session_id]
    assert await world.notes() == []
    world.checked.clear()
    world.answers = lambda payload: {"observations": []}
    assert (await world.review()).reviewed == 1 and world.checked == []  # nothing to look at


async def test_what_the_user_reacts_to_can_stand_elsewhere(world):
    await world.talk()
    world.answers = lambda payload: {"observations": [observation(is_elsewhere=True)]}
    await world.review()
    note, = await world.notes()
    assert note.behavior.endswith("(in something that is not part of the conversation)")
    assert world.checked[0]["notes"][0]["is_elsewhere"] is True


# ── What changes meanwhile ──────────────────────────────────────────


@pytest.mark.parametrize("change", ["forgotten", "gone", "reviewed"])
async def test_nothing_is_stored_if_the_conversation_changed_meanwhile(world, change):
    session_id = await world.talk()
    db = world.db.connection

    async def _send(payloads):
        async with world.db.transaction():
            if change == "forgotten":
                await db.execute("UPDATE messages SET content = ? WHERE role = 'user'", (FORGOTTEN_CHAR,))
            elif change == "gone":
                await db.execute("DELETE FROM messages")
                await db.execute("DELETE FROM sessions")
            else:
                await db.execute(
                    "INSERT INTO session_reviews (session_id, peer_id, message_count) VALUES (?, ?, 3)",
                    (session_id, world.peer_id),
                )
        return [{"observations": [observation()]}]

    result = await world.reviewer.review([session_id], _send, world.check)
    assert (result.reviewed, result.recorded, await world.notes()) == (0, 0, [])
    assert await world.reviewer.waiting(world.peer_id) == []


async def test_something_forgotten_elsewhere_costs_no_review(world):
    await world.talk()

    async def _send(payloads):
        world.db.erasures += 1
        return [{"observations": [observation()]}]

    result = await world.reviewer.review(await world.reviewer.waiting(world.peer_id), _send, world.check)
    assert result.recorded == 1


# ── What the model sees ─────────────────────────────────────────────


async def test_the_request_holds_no_belief_and_no_other_conversation(world):
    again = "How do I run the script on my machine? zebra"
    session_id = await world.talk([*BASE, ("assistant", "ok"), ("user", ASKED)], age=timedelta(minutes=30))
    async with world.db.transaction():
        await world.db.connection.execute(
            """INSERT INTO behavioral_notes (id, peer_id, kind, scope, lesson)
               VALUES ('i', ?, 'inference', 'universal', 'The user likes walruses')""", (world.peer_id,),
        )
        await world.db.connection.execute(
            """INSERT INTO behavioral_guidelines (peer_id, rank, inference_id, text, strength)
               VALUES (?, 1, 'i', 'The user likes walruses', 1)""", (world.peer_id,),
        )
    await world.talk([("user", again)], age=timedelta(minutes=20))
    world.answers = lambda payload: {"observations": []}
    await world.reviewer.review([session_id], world.send, world.check)
    seen = json.dumps(world.payloads)
    assert "quick_restart" in seen and "repeated_request" in seen
    assert "walrus" not in seen and "zebra" not in seen
    assert set(world.payloads[0]) == {"date", "messages"}


# ── In the cycle ────────────────────────────────────────────────────


class _Dreamer(FakeDreamer):
    """Answers reviews as told; `refusal` stops the account."""

    def __init__(self, review=lambda payload: {"observations": [observation()]}, **options) -> None:
        super().__init__(reviews=review, **options)
        self.refusal: Refusal | None = None

    async def poll_until_done(self, name: str) -> object:
        """Return a job, refused if so told."""
        job = type("Job", (), {"refusal": self.refusal})()
        return job


def _orchestrator(world: World, dreamer: FakeDreamer) -> DreamerOrchestrator:
    return DreamerOrchestrator(world.db, FakeEmbedder(), FakeZvec(), dreamer, None)


async def test_the_cycle_reviews_without_any_note(world):
    await world.talk()
    result = await _orchestrator(world, _Dreamer()).run_cycle(world.peer_id)
    assert (result.sessions_reviewed, result.behaviors_recorded, result.sessions_waiting) == (1, 1, 0)
    # The second look, and no distiller: a lone reaction has nothing in common with others.
    assert result.requests_sent == 2 and result.stopped is None
    assert result.behaviors_waiting == 0


async def test_notes_without_words_are_counted(world):
    turns = [*BASE, ("assistant", "Use python3 then."), ("user", ASKED)]
    session_id = await world.talk(turns)
    async with world.db.transaction():  # a long silence before the same question
        await world.db.connection.execute(
            """UPDATE messages SET created_at = strftime('%Y-%m-%dT%H:%M:%fZ', created_at, '+1 hour')
               WHERE rowid = (SELECT MAX(rowid) FROM messages WHERE session_id = ?)""", (session_id,),
        )
    silent = observation(2, None, reaction_quote=None, confirmation="implicit_signal",
                         signals=["long_gap", "repeated_request"])
    dreamer = _Dreamer(lambda p: {"observations": [observation(), silent]})
    result = await _orchestrator(world, dreamer).run_cycle(world.peer_id)
    assert (result.behaviors_recorded, result.behaviors_without_words) == (2, 1)


async def test_a_failed_review_changes_nothing_about_the_notes(world):
    for _ in range(22):
        await world.talk()
    await world.db.create_note(world.peer_id, "I live in Berlin", is_buffered=False)
    result = await _orchestrator(world, _Dreamer(lambda p: None)).run_cycle(world.peer_id)
    assert (result.notes_dreamed, result.notes_waiting, result.stopped) == (1, 0, None)
    assert len(result.failed_session_ids) == result.sessions_waiting == 22  # also the unsent ones


async def _days_pass(world: World, days: float) -> None:
    """Let the time until the next try shrink."""
    async with world.db.transaction():
        await world.db.connection.execute(
            "UPDATE review_failures SET retry_at = strftime('%Y-%m-%dT%H:%M:%fZ', retry_at, ?)",
            (f"-{days} days",),
        )


async def test_a_conversation_that_always_fails_is_tried_less_and_less(world):
    session_id = await world.talk()
    dreamer = _Dreamer(lambda p: {"observations": "none"})
    orchestrator = _orchestrator(world, dreamer)
    days_tried = []
    for day in range(40):
        before = len(dreamer.batches)
        result = await orchestrator.run_cycle(world.peer_id)
        if len(dreamer.batches) > before:
            days_tried.append(day)
            assert result.failed_session_ids == [session_id]
        assert result.sessions_waiting == 1  # it still waits, and is counted
        await _days_pass(world, 1)
    assert days_tried == [0, 1, 3, 7, 15, 31]


async def test_a_second_look_that_always_fails_is_put_off_as_well(world, monkeypatch):
    await world.talk()
    monkeypatch.setattr("tests.fakes.all_hold", lambda payload: {"checks": []})
    dreamer = _Dreamer()
    orchestrator = _orchestrator(world, dreamer)
    await orchestrator.run_cycle(world.peer_id)
    sent = len(dreamer.batches)
    await orchestrator.run_cycle(world.peer_id)
    assert (sent, len(dreamer.batches)) == (2, 2)

    monkeypatch.undo()
    await _days_pass(world, 1)
    assert (await orchestrator.run_cycle(world.peer_id)).sessions_reviewed == 1
    rows = await world.db.connection.execute("SELECT * FROM review_failures")
    assert await rows.fetchall() == []


async def test_one_put_off_does_not_hold_up_the_others(world):
    bad = await world.talk()
    await world.reviewer.put_off([bad])
    good = await world.talk(age=timedelta(days=3))
    result = await _orchestrator(world, _Dreamer()).run_cycle(world.peer_id)
    assert (result.sessions_reviewed, result.sessions_waiting) == (1, 1)
    assert await world.reviewer.waiting(world.peer_id) == [bad] and good != bad
    assert await world.reviewer.due(world.peer_id) == []


async def test_an_error_of_the_reviewer_is_none_of_the_cycle(world, monkeypatch):
    session_id = await world.talk()

    async def _break(*args):
        raise sqlite3.OperationalError("broken")

    orchestrator = _orchestrator(world, _Dreamer())
    monkeypatch.setattr(orchestrator._reviewer, "review", _break)
    result = await orchestrator.run_cycle(world.peer_id)
    assert (result.failed_session_ids, result.stopped) == ([session_id], None)


async def test_a_refused_account_stops_the_run_and_is_not_asked_again(world):
    await world.talk()
    dreamer = _Dreamer(lambda p: None)
    dreamer.refusal = Refusal(402, "inworld", "no credits")
    result = await _orchestrator(world, dreamer).run_cycle(world.peer_id)
    assert (result.stopped_status, result.failed_session_ids != []) == (402, True)
    assert await world.reviewer.due(world.peer_id) != []  # no fault of the conversation

    # Refused while it still worked on the notes: no review is sent.
    await world.db.create_note(world.peer_id, "I live in Berlin", is_buffered=False)
    dreamer.batches.clear()
    result = await _orchestrator(world, dreamer).run_cycle(world.peer_id)
    assert len(dreamer.batches) == 1 and result.sessions_waiting == 1


async def test_a_session_to_skip_is_left_out(world):
    first, second = await world.talk(), await world.talk(age=timedelta(days=3))
    result: CycleResult = await _orchestrator(world, _Dreamer()).run_cycle(world.peer_id, {first})
    assert (result.sessions_reviewed, result.sessions_waiting) == (1, 1)
    assert await world.reviewer.waiting(world.peer_id) == [first]
