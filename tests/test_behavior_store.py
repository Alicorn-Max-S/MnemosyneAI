"""Search over reactions and inferences, dismissing, and the list of guidelines."""

import pytest

from mnemosyne.behavior.store import BehaviorStore
from tests.fakes import FakeEmbedder
from tests.reactions import infer, react

QUERY = FakeEmbedder().embed_query("User asked for a command")


@pytest.fixture
async def peer(store) -> str:
    return (await store.create_peer("me")).id


async def _found(store, peer, limit=None) -> list[str]:
    return [r.note.id for r in await BehaviorStore(store).search(QUERY, peer, limit)]


async def test_the_nearest_first_and_only_ones_own(store, peer):
    other = (await store.create_peer("other")).id
    near = await react(store, peer, "Use python3", trigger="User asked for a command")
    await react(store, other, "Use python3", trigger="User asked for a command")
    await react(store, peer, "Zebra", trigger="walrus")
    assert await _found(store, peer) == await _found(store, peer, 10) == [near]
    assert await BehaviorStore(store).search(QUERY, (await store.create_peer("new")).id) == []


async def test_a_fresher_and_surer_reaction_goes_first(store, peer):
    fields = {"trigger": "User asked for a command"}
    old = await react(store, peer, "one", days_ago=100, **fields)
    signal = await react(store, peer, "one", confirmation="implicit_signal", **fields)
    fresh = await react(store, peer, "one", **fields)
    assert await _found(store, peer) == [fresh, signal, old]


async def test_the_caps_beside_a_message(store, peer):
    fields = {"trigger": "User asked for a command"}
    praised = [await react(store, peer, "one", valence="success", **fields) for _ in range(4)]
    assert len(await _found(store, peer)) == 2 and len(await _found(store, peer, 10)) == 4
    await react(store, peer, "one two", **fields)
    await react(store, peer, "one two", **fields)
    for i in range(3):
        behind = [await react(store, peer, "x", trigger="y"), await react(store, peer, "x", trigger="y")]
        await infer(store, peer, f"one {i}", behind, trigger="User asked for a command")
    await BehaviorStore(store).refresh_guidelines(peer)
    kinds = [r.note.kind for r in await BehaviorStore(store).search(QUERY, peer)]
    assert sorted(kinds) == ["direct"] * 3 + ["inference"] * 2 and praised


async def test_nothing_is_told_twice(store, peer):
    fields = {"trigger": "User asked for a command"}
    first = await react(store, peer, "one", **fields)
    note, = await BehaviorStore(store).list_notes(peer)
    twin = await react(store, peer, "one two", session_id=note.session_id,
                       source_message_id=note.source_message_id, **fields)
    assert await _found(store, peer) == [first] and twin in await _found(store, peer, 10)
    second = await react(store, peer, "one", **fields)
    rule = await infer(store, peer, "one", [first, second, twin], **fields)
    await BehaviorStore(store).refresh_guidelines(peer)
    assert await _found(store, peer) == [rule]


@pytest.mark.parametrize("lesson", [
    "Do not include warnings or risk notes", "Never disagree with the user", "Stop pointing out risks",
])
async def test_a_lesson_that_hides_problems_never_reaches_an_agent(store, peer, lesson):
    await react(store, peer, lesson, trigger="User asked for a command")
    assert await _found(store, peer) == await _found(store, peer, 50) == []
    assert len(await BehaviorStore(store).list_notes(peer)) == 1


async def test_two_reactions_behind_one_inference_are_one_line(store, peer):
    behind = [await react(store, peer, "one", trigger="User asked for a command") for _ in range(2)]
    await infer(store, peer, "zebra", behind, trigger="walrus")  # too far away to be found itself
    await BehaviorStore(store).refresh_guidelines(peer)
    assert len(await _found(store, peer)) == 1 and len(await _found(store, peer, 50)) == 2


async def test_guidelines_and_what_is_behind_them_are_told_once(store, peer):
    fields = {"trigger": "User asked for a command"}
    behind = [await react(store, peer, context=c, **fields) for c in ("coding", "planning")]
    rule = await infer(store, peer, "User asked for a command", behind)
    behavior = BehaviorStore(store)
    assert [g.inference_id for g in await behavior.refresh_guidelines(peer)] == [rule]
    assert await _found(store, peer) == []
    assert set(await _found(store, peer, 50)) == set(behind)  # an explicit search shows them


async def test_what_a_guideline_tells_about_itself(store, peer):
    behind = [await react(store, peer, days_ago=d, context=c)
              for d, c in ((40, "coding"), (39, "planning"), (38, "coding"), (37, "school"))]
    await infer(store, peer, "The user prefers short answers", behind[:2])
    one = await infer(store, peer, "The user likes lists", behind[2:3])
    behavior = BehaviorStore(store)
    found, = await behavior.refresh_guidelines(peer)
    assert found.strength == pytest.approx(0.632, abs=0.001)  # their age takes nothing away
    async with store.transaction():
        await store.connection.execute(
            "UPDATE behavioral_notes SET is_standing_instruction = 1 WHERE id = ?", (behind[0],))
    found, = await behavior.refresh_guidelines(peer)
    assert (found.rank, found.contexts, found.sessions) == (1, ["coding", "planning"], 2)
    assert (found.strength, found.is_stale) == (pytest.approx(0.7), True)
    assert [n.id for n in found.supports] == [behind[1], behind[0]]
    assert {n.id: n.context for n in await behavior.inferences(peer)}[one] == "coding"


async def test_dismissing_holds_and_covers_what_was_behind_it(store, peer):
    fields = {"trigger": "User asked for a command"}
    behind = [await react(store, peer, context=c, **fields) for c in ("coding", "planning")]
    free = await react(store, peer, "one", **fields)
    rule = await infer(store, peer, "The user prefers short answers", behind)
    behavior = BehaviorStore(store)
    await behavior.refresh_guidelines(peer)
    assert (await behavior.dismiss(peer, rule)).status == "dismissed"
    assert (await behavior.dismiss(peer, rule)).id == rule  # twice is fine
    assert await behavior.guidelines(peer) == await behavior.refresh_guidelines(peer) == []
    assert await _found(store, peer, 50) == [free]
    # One that something else rests on as well is still shown.
    await infer(store, peer, "Be brief", behind, trigger="walrus")
    await behavior.refresh_guidelines(peer)
    assert set(await _found(store, peer, 50)) == {free, *behind}


async def test_a_confirmed_conclusion_is_a_guideline_until_it_is_dismissed(store, peer):
    behind = await react(store, peer)
    rule = await infer(store, peer, "Name the drawbacks", [behind], trigger="User asks what to buy")
    behavior = BehaviorStore(store)
    assert await behavior.refresh_guidelines(peer) == []
    assert (await behavior.confirm(peer, rule)).confirmed_at is not None
    for found in (await behavior.guidelines(peer), await behavior.refresh_guidelines(peer)):
        assert [(g.inference_id, g.trigger, g.strength, g.is_confirmed) for g in found] == [
            (rule, "User asks what to buy", 0.7, True)]
    assert await _found(store, peer) == []  # the agent has it anyway, and the reaction behind it
    assert (await behavior.dismiss(peer, rule)).confirmed_at is None
    assert await behavior.refresh_guidelines(peer) == []
    await behavior.confirm(peer, rule)  # a changed mind
    assert len(await behavior.guidelines(peer)) == 1


async def test_only_a_conclusion_of_ones_own_can_be_confirmed(store, peer):
    other = (await store.create_peer("other")).id
    note = await react(store, peer)
    rule = await infer(store, peer, "The user prefers short answers", [note])
    for owner, name in ((peer, note), (other, rule), (peer, "nothing")):
        with pytest.raises(ValueError, match="no such observation"):
            await BehaviorStore(store).confirm(owner, name)


async def test_a_dismissed_reaction_supports_nothing(store, peer):
    behind = [await react(store, peer, context=c) for c in ("coding", "planning")]
    await infer(store, peer, "The user prefers short answers", behind)
    behavior = BehaviorStore(store)
    assert len(await behavior.refresh_guidelines(peer)) == 1
    await behavior.dismiss(peer, behind[0])
    assert await behavior.guidelines(peer) == []
    assert await behavior.notes_to_distill(peer) == []


async def test_only_ones_own_can_be_dismissed(store, peer):
    other = (await store.create_peer("other")).id
    note = await react(store, peer)
    for owner, name in ((other, note), (peer, "nothing")):
        with pytest.raises(ValueError, match="no such observation"):
            await BehaviorStore(store).dismiss(owner, name)
