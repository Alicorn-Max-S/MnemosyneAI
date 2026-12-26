"""What several reactions have in common is concluded once, and only if both calls agree."""

import json
import re
from pathlib import Path

import pytest

from mnemosyne.behavior import distiller as module
from mnemosyne.behavior import prompts
from mnemosyne.behavior.distiller import BehaviorDistiller
from mnemosyne.behavior.store import BehaviorStore
from mnemosyne.dreamer.chat_client import Refusal
from mnemosyne.dreamer.orchestrator import DreamerOrchestrator
from tests.fakes import FakeDreamer, FakeEmbedder, FakeZvec, agrees
from tests.reactions import infer, react

SHORT = "The user prefers short, direct answers"


def new(*evidence: str, **changes: object) -> dict:
    """Return a proposal for a new inference."""
    return {"lesson": SHORT, "situation": None, "scope": "universal", "evidence": list(evidence),
            "hides_problems": False} | changes


class World:
    """A peer with reactions, and a distiller whose models are written in the test."""

    def __init__(self, db, peer_id: str) -> None:
        self.db, self.peer_id, self.store = db, peer_id, BehaviorStore(db)
        self.distiller = BehaviorDistiller(db, FakeEmbedder())
        self.payloads: list[dict] = []
        self.rules: list[dict] = []
        self.compared: list[dict] = []
        self.matches = lambda moment: {}
        self.proposes = lambda payload: {"new": [new(*(m["id"] for m in payload["moments"]))]}
        self.verdict = lambda rule: {}

    async def _match(self, payloads: list[dict]) -> list[dict | None]:
        """Answer for each reaction, or leave out one for which the test says None."""
        self.compared += payloads
        return [{"moments": [
            {"id": m["id"], "for": [], "against": []} | found for m in p["moments"]
            if (found := self.matches(m)) is not None
        ]} for p in payloads]

    async def _draw(self, payloads: list[dict]) -> list[dict | None]:
        self.payloads += payloads
        return [self.proposes(p) for p in payloads]

    async def _check(self, rules: list[dict]) -> list[dict | None]:
        self.rules += rules
        answers = [(r, self.verdict(r)) for r in rules]
        return [None if a is None else agrees(r) | a for r, a in answers]

    async def run(self, **options):
        return await self.distiller.run(
            self.peer_id, self._match, self._draw, self._check, **options)

    async def lessons(self) -> list[str]:
        return [n.lesson for n in await self.store.inferences(self.peer_id)]

    async def react(self, *args, **fields) -> str:
        return await react(self.db, self.peer_id, *args, **fields)

    async def evidence(self, inference_id: str) -> tuple[set[str], set[str]]:
        found = (await self.store.evidence_of([inference_id]))[inference_id]
        return {n.id for n in found.supports}, {n.id for n in found.contradicts}


@pytest.fixture
async def world(store) -> World:
    return World(store, (await store.create_peer("me")).id)


async def test_two_conversations_make_an_inference(world):
    ids = {await world.react(), await world.react(days_ago=3, context="planning")}
    result = await world.run()
    assert (result.seen, result.created, result.failed_ids) == (2, 1, [])
    found, = await world.store.inferences(world.peer_id)
    assert (found.lesson, found.scope, found.status) == (SHORT, "universal", "active")
    assert await world.evidence(found.id) == (ids, set())
    # The second call hears the rule and the quotes, not what the first one claimed.
    rule, = world.rules
    assert set(rule) == {"rule", "moments"}
    assert "noted" not in json.dumps(rule) and "user_said" in rule["moments"][0]


async def test_one_conversation_is_not_enough_unless_the_user_stated_a_rule(world):
    session = (await world.db.create_session(world.peer_id)).id
    for _ in range(3):
        await world.react(session_id=session)
    result = await world.run()
    assert (result.seen, result.created) == (3, 0)
    assert world.payloads == []  # they can share nothing with each other
    # Nor is a check paid for a proposal from one conversation beside others.
    await world.react(days_ago=2)
    world.proposes = lambda p: {"new": [new("M1", "M2", "M3")]}
    assert (await world.run()).dropped["too_few_sessions"] == 1 and world.rules == []
    await world.react(session_id=session, is_standing_instruction=True, days_ago=0.1)
    world.proposes = lambda p: {"new": [new(p["moments"][-1]["id"])]}
    assert (await world.run()).created == 1


@pytest.mark.parametrize(("change", "rule"), [
    ({"lesson": None}, "bad_value"),
    ({"scope": "everywhere"}, "bad_value"),
    ({"lesson": "The user " + "x " * 60}, "too_long"),
    ({"lesson": "Keep answers short"}, "not_about_the_user"),
    ({"lesson": "The user prefers python3"}, "names_a_tool"),
    ({"lesson": "The user wants version 3.5 used"}, "names_a_tool"),
    ({"lesson": "The user wants the v2 format"}, "names_a_tool"),
    ({"lesson": "The user wants Pandas code"}, "names_a_tool"),
    ({"lesson": "The user wants docker commands"}, "names_a_tool"),
    ({"scope": "situational"}, "no_trigger"),
    ({"hides_problems": True}, "hides_problems"),
    ({"hides_problems": None}, "hides_problems"),
    ({"lesson": "The user does not want to be contradicted"}, "hides_problems"),
    ({"lesson": "The user wants answers without caveats"}, "hides_problems"),
    ({"evidence": ["M1", "M99"]}, "too_few_sessions"),
])
async def test_what_code_drops_before_the_second_call(world, change, rule):
    await world.react()
    await world.react()
    world.proposes = lambda p: {"new": [new("M1", "M2", **change)]}
    result = await world.run()
    assert result.dropped[rule] == 1 and await world.lessons() == [] and world.rules == []
    assert [r for r, _ in result.dropped_lessons] == [rule]


@pytest.mark.parametrize("lesson", [
    "The user wants answers in English.", "The user wants no flattery", "The user wants what I checked named",
    "The user wants word limits kept", "The user wants answers under 200 words.",
    "The user wants 3 options to choose from",
])
async def test_what_code_lets_through(world, lesson):
    await world.react()
    await world.react()
    world.proposes = lambda p: {"new": [new("M1", "M2", lesson=lesson)]}
    assert (await world.run()).created == 1


@pytest.mark.parametrize(("answer", "rule"), [
    ({"verdict": "partly"}, "not_supported"),
    ({"everywhere": False}, "not_everywhere"),
    ({"hides_problems": True}, "hides_problems"),
    # One reaction does not bear out its lesson. What is left is one conversation.
    ({"moments": [{"id": "M1", "shows": "for"}, {"id": "M2", "shows": "neither"}]}, "too_few_sessions"),
    ({"moments": "?"}, "too_few_sessions"),
])
async def test_what_the_second_call_refuses(world, answer, rule):
    await world.react()
    await world.react()
    world.verdict = lambda r: answer
    result = await world.run()
    assert result.dropped[rule] == 1 and await world.lessons() == []


@pytest.mark.parametrize(("situation", "fits", "stored"), [
    ("User asks for code", True, True), ("User asks for code", False, False), (None, True, False),
])
async def test_what_does_not_hold_everywhere_is_kept_for_its_situation(world, situation, fits, stored):
    await world.react()
    await world.react()
    world.proposes = lambda p: {"new": [new("M1", "M2", situation=situation)]}
    world.verdict = lambda r: {"everywhere": False, "situation_fits": fits}
    result = await world.run()
    assert (result.created, result.dropped["not_everywhere"]) == (stored, not stored)
    assert world.rules[0].get("situation") == situation
    if stored:
        found, = await world.store.inferences(world.peer_id)
        assert (found.scope, found.trigger) == ("situational", situation)
        vector = (await world.store.vectors_of([found.id]))[found.id]
        assert vector == pytest.approx(FakeEmbedder().embed_document(f"{situation}. {SHORT}"), abs=1e-6)


async def test_a_universal_one_is_not_tied_to_its_situation(world):
    await world.react()
    await world.react()
    world.proposes = lambda p: {"new": [new("M1", "M2", situation="User asks for code")]}
    await world.run()
    found, = await world.store.inferences(world.peer_id)
    assert (found.scope, found.trigger) == ("universal", None)


async def _known(world, lesson: str = SHORT) -> str:
    """Store an inference that rests on two reactions of its own."""
    return await infer(world.db, world.peer_id, lesson, [await world.react(), await world.react()])


async def test_reactions_are_added_for_and_against_when_both_calls_agree(world):
    known = await _known(world)
    before, _ = await world.evidence(known)
    more, less, unclear, both = [await world.react(days_ago=d) for d in (0.4, 0.3, 0.2, 0.1)]
    says = {"M1": {"for": ["K1"]}, "M2": {"against": ["K1", "K9"]}, "M3": {"against": ["K1"]},
            "M4": {"for": ["K1"], "against": ["K1"]}}
    world.matches = lambda m: says[m["id"]]
    world.proposes = lambda p: {"new": []}
    shows = {"M1": "for", "M2": "against", "M3": "neither"}
    world.verdict = lambda r: {
        "moments": [{"id": m["id"], "shows": shows[m["id"]]} for m in r["moments"]]}
    result = await world.run()
    assert (result.supported, result.contradicted) == (1, 1)
    assert dict(+result.dropped) == {"both_ways": 1, "unknown_id": 1, "not_shown": 1}
    assert await world.evidence(known) == (before | {more}, {less})
    assert await world.lessons() == [SHORT]
    # Something new is looked for only in what fitted nothing, and without what is known.
    assert [m["id"] for m in world.payloads[0]["moments"]] == ["M2", "M3", "M4"]
    assert set(world.payloads[0]) == {"moments"}


async def test_nothing_is_asked_that_has_no_answer(world):
    await world.react()
    await world.run()
    assert (world.compared, world.payloads) == ([], [])  # nothing is known, and one shares nothing
    await _known(world)
    await world.react()
    world.matches = lambda m: {"for": ["K1"]}
    assert (await world.run()).supported == 2
    assert len(world.compared) == 1 and world.payloads == []  # everything fitted


async def test_every_reaction_is_answered_for(world, monkeypatch):
    monkeypatch.setattr(module, "BEHAVIOR_MATCHES_PER_REQUEST", 2)
    await _known(world)
    for days in (0.5, 0.4, 0.3, 0.2, 0.1):
        await world.react(days_ago=days)
    world.proposes = lambda p: {"new": []}
    world.matches = lambda m: None if m["id"] in ("M2", "M5") else {}
    result = await world.run()
    assert [len(p["moments"]) for p in world.compared] == [2, 2, 1]
    # One left out of a reply is counted. A part without any answer waits for another try.
    assert (result.dropped["not_answered"], result.seen, len(result.failed_ids)) == (1, 4, 1)
    assert "M5" not in [m["id"] for m in world.payloads[0]["moments"]]


async def test_the_same_in_other_words_is_support_and_a_dismissed_one_stays_so(world):
    first = [await world.react(), await world.react()]
    known = await infer(world.db, world.peer_id, SHORT, first)
    await world.store.dismiss(world.peer_id, known)
    ids = {await world.react(), await world.react()}
    world.proposes = lambda p: {"new": [new("M1", "M2", lesson="The user wants brief answers")]}
    world.verdict = lambda r: {"same_as": r["similar"][0]["id"]}
    result = await world.run()
    assert (result.created, result.supported, result.dropped["same_as"]) == (0, 2, 1)
    assert world.compared[0]["rules"] == [{"id": "X1", "rule": SHORT}]
    assert await world.evidence(known) == ({*first, *ids}, set())
    assert [n.status for n in await world.store.inferences(world.peer_id)] == ["dismissed"]


async def test_a_dismissed_one_takes_up_what_fits_it(world):
    known = await _known(world)
    await world.store.dismiss(world.peer_id, known)
    await world.react()
    world.matches = lambda m: {"for": ["X1"]}
    assert (await world.run()).supported == 1 and world.payloads == []
    assert [n.status for n in await world.store.inferences(world.peer_id)] == ["dismissed"]


async def test_the_very_same_words_are_no_new_inference(world):
    known = await infer(world.db, world.peer_id, SHORT, [await world.react(), await world.react()])
    await world.store.dismiss(world.peer_id, known)
    await world.react()
    await world.react()
    world.proposes = lambda p: {"new": [new("M1", "M2", lesson=SHORT.lower() + ".")]}
    assert (await world.run()).supported == 2
    assert len(await world.lessons()) == 1


async def test_two_proposals_for_one_thing_become_one(world):
    ids = {await world.react() for _ in range(4)}
    world.proposes = lambda p: {"new": [
        new("M1", "M2"), new("M3", "M4", lesson="The user wants brief answers")]}
    world.verdict = lambda r: {"same_as": "N1"} if "similar" in r else {}
    await world.run()
    found, = await world.store.inferences(world.peer_id)
    assert (await world.evidence(found.id))[0] == ids


async def test_the_opposite_of_a_dismissed_one_is_allowed(world):
    known = await infer(world.db, world.peer_id, SHORT, [await world.react(), await world.react()])
    await world.store.dismiss(world.peer_id, known)
    await world.react()
    await world.react()
    long = "The user prefers long, direct answers"
    world.proposes = lambda p: {"new": [new("M1", "M2", lesson=long)]}
    assert (await world.run()).created == 1
    assert world.rules[0]["similar"] == [{"id": "X1", "rule": SHORT}]


async def test_an_unused_reaction_comes_back_only_beside_a_new_one(world):
    first = await world.react()
    world.proposes = lambda p: {"new": []}
    assert (await world.run()).seen == 1
    assert (await world.run()).seen == 0 and world.payloads == []  # no request
    await world.react()
    world.proposes = lambda p: {"new": [new("M1", "M2")]}
    assert (await world.run()).created == 1
    assert len(world.payloads[0]["moments"]) == 2
    assert first in (await world.evidence((await world.store.inferences(world.peer_id))[0].id))[0]


async def test_unseen_ones_come_first_whatever_their_age(world, monkeypatch):
    monkeypatch.setattr(module, "BEHAVIOR_DISTILL_DIRECT_LIMIT", 2)
    await world.react(days_ago=1)
    await world.react(days_ago=2)
    world.proposes = lambda p: {"new": []}
    await world.run()
    old = await world.react(days_ago=90)
    assert (await world.run()).seen == 1
    assert await world.distiller.waiting(world.peer_id) == []
    assert len(world.payloads[1]["moments"]) == 2 and old


@pytest.mark.parametrize("reply", [None, {}, {"new": "?"}])
async def test_no_usable_answer_leaves_them_waiting(world, reply):
    ids = {await world.react(), await world.react()}
    world.proposes = lambda p: reply
    result = await world.run()
    assert set(result.failed_ids) == ids == set(await world.distiller.waiting(world.peer_id))
    assert (await world.run(skip=ids)).failed_ids == [] and len(world.payloads) == 1


async def test_without_a_verdict_only_those_behind_the_proposal_wait(world):
    for days in (3, 2, 1):
        await world.react(days_ago=days)
    world.proposes = lambda p: {"new": [new("M1", "M2")]}
    world.verdict = lambda r: None
    result = await world.run()
    assert (result.seen, len(result.failed_ids), await world.lessons()) == (1, 2, [])


@pytest.mark.parametrize("change", ["forgotten", "dismissed"])
async def test_nothing_is_stored_if_something_went_meanwhile(world, change):
    first = await world.react()
    await world.react()

    async def _check(rules):
        if change == "forgotten":
            world.db.erasures += 1
        else:
            await world.store.dismiss(world.peer_id, first)
        return [agrees(r) for r in rules]

    world._check = _check
    result = await world.run()
    assert result.failed_ids and result.created == 0 and await world.lessons() == []


def test_every_prompt_is_defined_once():
    source = Path(prompts.__file__).read_text()
    names = re.findall(r"^(\w+) = ", source, re.MULTILINE)
    assert len(names) == len(set(names)) and {"MATCH_PROMPT", "DISTILL_PROMPT", "CHECK_PROMPT"} <= set(names)


# ── In the cycle ────────────────────────────────────────────────────


def _orchestrator(world: World, dreamer: FakeDreamer) -> DreamerOrchestrator:
    return DreamerOrchestrator(world.db, FakeEmbedder(), FakeZvec(), dreamer, None)


def _all_together(payload: dict) -> dict:
    """Propose one inference from everything shown."""
    return {"new": [new(*(m["id"] for m in payload["moments"]))]}


async def test_the_cycle_distils_and_chooses_guidelines_without_any_note(world):
    await world.react()
    await world.react(context="planning")
    dreamer = FakeDreamer(distils=_all_together)
    orchestrator = _orchestrator(world, dreamer)
    result = await orchestrator.run_cycle(world.peer_id)
    assert (result.inferences_created, result.guidelines, result.behaviors_distilled) == (1, 1, 2)
    assert (result.requests_sent, result.behaviors_waiting) == (2, 0)
    before = await world.store.guidelines(world.peer_id)
    result = await orchestrator.run_cycle(world.peer_id)
    assert (result.requests_sent, result.guidelines) == (0, 1)
    after, = await world.store.guidelines(world.peer_id)
    assert after.model_dump(exclude={"strength", "supports"}) == before[0].model_dump(
        exclude={"strength", "supports"})
    assert after.strength == pytest.approx(before[0].strength, abs=1e-5)


async def test_a_failure_there_costs_nothing_else(world, monkeypatch):
    ids = {await world.react(), await world.react()}
    await world.db.create_note(world.peer_id, "I live in Berlin", is_buffered=False)
    orchestrator = _orchestrator(world, FakeDreamer(distils=lambda p: None))
    result = await orchestrator.run_cycle(world.peer_id)
    assert (result.notes_dreamed, result.stopped, set(result.failed_behavior_ids)) == (1, None, ids)

    async def _break(*args, **kwargs):
        raise RuntimeError("broken")

    monkeypatch.setattr(orchestrator._distiller, "run", _break)
    result = await orchestrator.run_cycle(world.peer_id)
    assert (result.stopped, set(result.failed_behavior_ids)) == (None, ids)


async def test_a_refused_account_is_not_asked(world):
    await world.react()
    await world.db.create_note(world.peer_id, "I live in Berlin", is_buffered=False)

    class _Refused(FakeDreamer):
        async def poll_until_done(self, name):
            return type("Job", (), {"refusal": Refusal(402, "inworld", "no credits")})()

    dreamer = _Refused()
    result = await _orchestrator(world, dreamer).run_cycle(world.peer_id)
    assert len(dreamer.batches) == 1 and result.behaviors_waiting == 1


@pytest.mark.parametrize(("sessions", "failing", "distilled"), [(21, 0, 0), (20, 0, 2), (30, 30, 2)])
async def test_it_waits_while_many_conversations_can_still_be_reviewed(
    world, monkeypatch, sessions, failing, distilled
):
    await world.react()
    await world.react()
    orchestrator = _orchestrator(world, FakeDreamer(reviews=lambda p: None))
    waiting = [f"s{i}" for i in range(sessions)]

    async def _waiting(peer_id):
        return waiting

    monkeypatch.setattr(orchestrator._reviewer, "due", _waiting)
    monkeypatch.setattr("mnemosyne.dreamer.orchestrator.BEHAVIOR_REVIEWS_PER_CYCLE", 20)

    async def _no_review(*args):
        return None

    monkeypatch.setattr(orchestrator, "_review", _no_review)
    result = await orchestrator.run_cycle(world.peer_id, waiting[:failing])
    assert result.behaviors_distilled == distilled
