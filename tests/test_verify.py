"""What code checks about a statement before any model judges it, and how it reads the judge."""

import pytest

from mnemosyne.dreamer.verify import (
    IS_OVER,
    NO_DATE,
    NOT_MEANT,
    ONE_MOMENT,
    UNNAMED,
    USER_CORRECTED,
    Claim,
    EvidenceChecker,
    accept,
    card_section,
    evidence_quote,
    form_problem,
    limit_kind,
    may_try_again,
    read_verdicts,
)
from mnemosyne.models import NewNote, Note
from tests.fakes import SUPPORTED


def _known(content: str) -> Note:
    """A statement that is stored already."""
    now = "2026-03-02T12:00:00Z"
    return Note(id="a", peer_id="p", content=content, created_at=now, updated_at=now)


class _Desk:
    """One person's notes, and claims checked against them."""

    def __init__(self, store, peer_id: str) -> None:
        self.store, self.peer_id = store, peer_id
        self.checker = EvidenceChecker(store)

    async def note(self, content: str, day: str = "2026-03-02", **fields: object) -> Note:
        session = await self.store.create_session(self.peer_id)
        note, = await self.store.create_notes(
            self.peer_id, [NewNote(content=content, is_buffered=False, **fields)],
            session_id=session.id, created_at=f"{day}T12:00:00Z",
        )
        return note

    async def said(self, text: str, quote: str, reply: str | None = None) -> Note:
        """A note from a message, which the assistant may have answered."""
        session = await self.store.create_session(self.peer_id)
        message = await self.store.add_message(session.id, self.peer_id, "user", text)
        if reply:
            await self.store.add_message(session.id, self.peer_id, "assistant", reply)
        at = text.index(quote)
        note, = await self.store.create_notes(
            self.peer_id, [NewNote(content=quote, source_start=at, source_end=at + len(quote),
                                   passage_start=0, passage_end=len(text), is_buffered=False)],
            session_id=session.id, source_message_id=message.id,
        )
        return note

    async def check(self, content: str, *cited: tuple[Note | str, str], kind: str = "fact",
                    offered: list[Note] | None = None, **fields: object) -> Claim:
        """Check a claim. By default every cited note was in the request."""
        claim = Claim(kind, content, cited=[
            (n if isinstance(n, str) else n.id, quote) for n, quote in cited
        ], **fields)
        notes = [n for n, _ in cited if isinstance(n, Note)] if offered is None else offered
        await self.checker.check(claim, self.peer_id, {n.id: n for n in notes})
        return claim


@pytest.fixture
async def desk(store) -> _Desk:
    return _Desk(store, (await store.create_peer("me")).id)


# ── Evidence that does not count ────────────────────────────────────


async def test_an_invented_id_and_a_note_that_was_not_in_the_request(desk):
    hidden = await desk.note("I can't eat nuts")
    claim = await desk.check("The user can't eat nuts.", ("made-up", "can't eat nuts"))
    assert "not in the request" in claim.refused
    claim = await desk.check("The user can't eat nuts.", (hidden, "can't eat nuts"), offered=[])
    assert "not in the request" in claim.refused
    assert "none cited" in (await desk.check("The user can't eat nuts.")).refused


@pytest.mark.parametrize("quote", [
    "I can eat nuts", "can't eat any nuts", "shrimp", "I can't eat nuts at all", "",
])
async def test_an_altered_quote(desk, quote):
    note = await desk.note("I can't eat nuts, so no pesto")
    assert "quote" in (await desk.check("The user can't eat nuts.", (note, quote))).refused


async def test_a_quote_filed_under_the_note_next_to_it_is_found(desk):
    beside = await desk.note("went to the new satay place")
    right = await desk.note("my lips went numb from the peanut sauce")
    cited = "my lips went numb"
    claim = await desk.check("The user's lips went numb from peanut sauce.", (beside, cited),
                             offered=[beside, right])
    assert claim.refused is None and [e.note.id for e in claim.evidence] == [right.id]
    # Only among the notes of the request, only the exact words, and never for a made-up note.
    for quote, note, offered in (
        (cited, beside, [beside]), ("my lips got numb", beside, [beside, right]),
        ("lips", beside, [beside, right]), (cited, "made-up", [beside, right]),
    ):
        claim = await desk.check("The user's lips went numb.", (note, quote), offered=offered)
        assert claim.refused


async def test_the_quote_is_kept_in_the_users_own_characters(desk):
    note = await desk.note("I CAN’T  eat nuts, so no pesto")
    claim = await desk.check("The user can't eat nuts.", (note, "i can't eat nuts"))
    assert claim.refused is None
    assert [e.quote for e in claim.evidence] == ["I CAN’T  eat nuts, so no pesto"]  # with its "no"


async def test_an_agent_note_a_statement_and_a_corrected_note_are_no_evidence(desk, store):
    agent = await desk.note("The user can't eat nuts", trust="agent")
    statement = await desk.note("The user can't eat nuts", note_type="inference")
    wrong = await desk.note("I can't eat nuts")
    await store.invalidate_note(wrong.id)
    other = await store.create_note((await store.create_peer("you")).id, "I can't eat nuts")
    for note, why in ((agent, "did not write"), (statement, "a statement"), (wrong, "corrected"),
                      (other, "not in the request")):
        claim = await desk.check("The user can't eat nuts.", (note, "can't eat nuts"))
        assert why in claim.refused
    good = await desk.note("no nuts for me")
    claim = await desk.check(
        "The user can't eat nuts.", (agent, "can't eat nuts"), (good, "no nuts for me")
    )
    assert claim.refused is None and [e.note.id for e in claim.evidence] == [good.id]


async def test_words_pasted_around_a_note_are_not_the_users(desk):
    note = await desk.said("My aunt wrote: I can't eat nuts. I miss her", "I miss her")
    claim = await desk.check("The user can't eat nuts.", (note, "I can't eat nuts"))
    assert claim.refused


# ── How much evidence ───────────────────────────────────────────────


async def test_a_rule_needs_one_quote_and_a_pattern_two_occasions(desk, store):
    first = await desk.note("no shoes inside, please")
    assert (await desk.check("Nobody wears shoes in the user's home.",
                             (first, "no shoes inside"), kind="rule")).refused is None
    run = await desk.note("went for a run")
    same_day, = await store.create_notes(
        desk.peer_id, [NewNote(content="ran again tonight")], session_id=run.session_id,
        created_at=run.created_at,
    )
    claim = ("The user tends to go running.", (run, "went for a run"))
    assert "one occasion" in (await desk.check(*claim, kind="pattern")).refused
    assert "one occasion" in (await desk.check(
        *claim, (same_day, "ran again tonight"), kind="pattern"
    )).refused
    later = await desk.note("another run done", "2026-03-09")
    assert (await desk.check(*claim, (later, "another run done"), kind="pattern")).refused is None


async def test_a_statement_has_a_known_form(desk):
    note = await desk.note("I can't eat nuts")
    cited = note, "I can't eat nuts"
    for claim in (
        await desk.check("The user can't eat nuts.", cited, kind="guess"),
        await desk.check("", cited),
        await desk.check("The user can't eat nuts" + "!" * 200, cited),
        await desk.check("Can't eat nuts.", cited),
    ):
        assert claim.refused
    assert (await desk.check("Bram can't eat nuts.", cited, about="cousin")).refused is None


async def test_a_doubt_or_a_source_must_survive(desk):
    maybe = await desk.note("I might be allergic to kiwi")
    doctor = await desk.note("my doctor says it's asthma")
    for note, bad, good in (
        (maybe, "The user is allergic to kiwi.", "The user might be allergic to kiwi."),
        (doctor, "The user has asthma.", "According to the user's doctor, the user has asthma."),
    ):
        assert "certainty" in (await desk.check(bad, (note, note.content))).refused
        assert (await desk.check(good, (note, note.content))).refused is None
    sure = await desk.note("kiwi makes my lips swell")
    assert (await desk.check("The user is allergic to kiwi.", (maybe, maybe.content),
                             (sure, sure.content))).refused is None
    wine = await desk.note("said yes to wine but I'm not a drinker really")
    assert (await desk.check("The user is not really a drinker.",
                             (wine, wine.content))).refused is None
    # The doubt can be about another part of what they said, which the second call judges.
    for quote, content in (
        ("ines says my accent is bad but she is my sister", "The user's sister is Ines."),
        ("i play bass in case i never said", "The user plays bass."),
    ):
        note = await desk.note(quote)
        assert (await desk.check(content, (note, quote))).refused is None
    told = await desk.note("I told Priya I'd water her plants")
    assert (await desk.check("The user promised Priya to water her plants.",
                             (told, told.content))).refused is None


async def test_a_number_must_come_from_somewhere(desk):
    rent = await desk.note("my rent is $1,400")
    assert (await desk.check("The user pays $1400 rent.", (rent, rent.content))).refused is None
    assert "number" in (await desk.check("The user pays $900 rent.", (rent, rent.content))).refused
    test = await desk.note("my test is on Monday", event_start="2026-04-06", event_quote="on Monday")
    assert (await desk.check("The user has a test on 6 April 2026.",
                             (test, test.content))).refused is None
    assert "number" in (await desk.check("The user has a test on 7 April 2026.",
                                         (test, test.content))).refused
    message = await desk.store.add_message(
        rent.session_id, desk.peer_id, "assistant", "Is 60 euros a week for food the limit?"
    )
    budget = await desk.note("yes, not more", context_message_id=message.id,
                             context_quote="Is 60 euros a week for food the limit?")
    assert (await desk.check("The user spends at most 60 euros a week on food.",
                             (budget, "yes, not more"))).refused is None
    summer = await desk.note("off to Lisbon in the summer", "2026-12-08")
    assert (await desk.check("The user plans to go to Lisbon in the summer of 2027.",
                             (summer, summer.content))).refused is None
    assert "number" in (await desk.check("The user plans to go to Lisbon in 2031.",
                                         (summer, summer.content))).refused
    words = await desk.note("I can do sixty a week for food")  # left to the second call
    assert (await desk.check("The user spends at most 60 a week on food.",
                             (words, words.content))).refused is None


async def test_who_somebody_is_comes_with_the_users_words_for_it(desk, store):
    milk = await desk.note("jo cant have milk so we got the oat one")
    who = await desk.note("jo is my flatmate")
    await desk.note("jo is not the flatmate i would have picked, but she is fine really")
    claim = await desk.check("The user's flatmate Jo cannot have milk.", (milk, "jo cant have milk"))
    assert claim.refused is None and [e.quote for e in claim.evidence][1:] == ["jo is my flatmate"]
    # Not when it is there already, when nobody said so, or when it no longer holds.
    claim = await desk.check("The user's flatmate Jo cannot have milk.", (milk, milk.content),
                             (who, who.content))
    assert len(claim.evidence) == 2
    claim = await desk.check("The user's friend Jo cannot have milk.", (milk, milk.content))
    assert len(claim.evidence) == 1
    await store.invalidate_note(who.id)
    claim = await desk.check("The user's sister Jo cannot have milk.", (milk, milk.content))
    assert len(claim.evidence) == 1


async def test_what_the_assistant_disputed_is_kept_in_its_own_words(desk):
    note = await desk.said("Garlic cures colds. Trust me", "Garlic cures colds",
                           reply="There is no  evidence for that, sadly.")
    claim = await desk.check("The user believes that garlic cures colds.",
                             (note, note.content), disputed_by="there is no evidence")
    assert claim.evidence[0].disputed_by == "There is no  evidence"
    claim = await desk.check("The user believes that garlic cures colds.",
                             (note, note.content), disputed_by="garlic is poison")
    assert claim.evidence[0].disputed_by is None


# ── Words that no longer hold ───────────────────────────────────────


@pytest.mark.parametrize(("quote", "gone", "kept"), [
    ("I live in Berlin", ["I live in Berlin"], None),
    ("in Berlin", ["I live in Berlin"], None),
    ("with my sister Ana", ["I live in Berlin"], "with my sister Ana"),
    ("I live in Berlin with my sister Ana", ["I live in Berlin"], "with my sister Ana"),
    ("I live in Berlin with my sister Ana", [], "I live in Berlin with my sister Ana"),
    ("Berlin with my", ["I live in Berlin"], None),
])
def test_a_quote_never_rests_on_replaced_words(quote, gone, kept):
    assert evidence_quote("I live in Berlin with my sister Ana", quote, gone) == kept


def test_a_quote_takes_its_not_and_if_along():
    assert evidence_quote("I don't think I can eat nuts", "I can eat nuts", []) == (
        "I don't think I can eat nuts"
    )
    # But not when that brings back what was replaced.
    assert evidence_quote("I live in Rome with Ana, who isn't working", "with Ana, who", [
        "I live in Rome"
    ]) == "with Ana, who"


async def test_a_note_replaced_in_part_supports_what_is_left(desk, store):
    old = await desk.note("I live in Berlin with my sister Ana")
    new = await desk.note("I moved to Munich", "2026-05-01")
    await store.supersede_note(old.id, new.id, "I live in Berlin", "I moved to Munich")
    assert (await desk.check("The user lives in Berlin.", (old, "I live in Berlin"))).refused
    claim = await desk.check("The user has a sister called Ana.", (old, old.content))
    assert claim.refused is None and claim.evidence[0].quote == "with my sister Ana"
    await store.supersede_note(old.id, new.id, None)
    again = await desk.note("I moved to Rome", "2026-06-01")
    await store.supersede_note(old.id, again.id, None)
    claim = await desk.check("The user has a sister called Ana.", (old, "with my sister Ana"))
    assert "replaced" in claim.refused


async def test_replaced_words_from_a_copy_with_other_wording_rule_the_note_out(desk, store):
    note = await desk.note("Berlin is home, and Ana lives with me")
    copy = await desk.note("I live in Berlin with my sister Ana")
    await store.merge_notes(note.id, [copy.id])
    new = await desk.note("I moved to Munich", "2026-05-01")
    await store.supersede_note(copy.id, new.id, "I live in Berlin")
    claim = await desk.check("Ana lives with the user.", (note, "Ana lives with me"))
    assert "replaced" in claim.refused


# ── The second call ─────────────────────────────────────────────────


@pytest.mark.parametrize(("verdict", "why"), [
    ({}, None),
    ({"adds": "None"}, None),
    ({"adds": "severely"}, "severely"),
    ({"verdict": "partly"}, "follow"),
    ({"verdict": "unsupported"}, "follow"),
    ({"meant": False}, "seriously"),
    ({"meant": None}, "seriously"),
    ({"over": True}, "over"),
    ({"about": "brother"}, "somebody else"),
])
def test_every_part_of_a_verdict_has_to_agree(verdict, why):
    refused = accept(Claim("fact", "The user is allergic to nuts."), {**SUPPORTED, **verdict})
    assert refused is None if why is None else why in refused


@pytest.mark.parametrize(("fields", "why", "again"), [
    ({}, "it says more than the quotes: daily", False),  # one quote with no place on the card
    ({"section": "professional"}, "it says more than the quotes: daily", True),
    ({"cited": [("a", "x"), ("b", "y")]}, "it says more than the quotes: daily", True),
    ({}, NO_DATE, True),
    *(({"section": "professional"}, why, False) for why in (NOT_MEANT, IS_OVER, ONE_MOMENT, USER_CORRECTED)),
    *(({"limit": kind}, why, True) for kind in ("body", "money") for why in (NOT_MEANT, IS_OVER, ONE_MOMENT)),
    ({"limit": "body"}, USER_CORRECTED, False),
    ({"limit": "body", "adds_to": _known("x")}, "it says more than the quotes: x", False),
])
def test_what_gets_a_second_try(fields, why, again):
    assert may_try_again(Claim("fact", "x", refused=why, **fields)) is again


def test_verdicts_are_read_by_number():
    good = {"n": "2", **SUPPORTED}
    assert read_verdicts({"verdicts": [good, 3, {"n": 1}, {"verdict": "supported"}]}) == {2: good}
    for reply in (None, {}, {"verdicts": 3}, {"verdicts": []}):
        assert read_verdicts(reply) is None


@pytest.mark.parametrize(("content", "writer", "checker", "limit", "section", "place"), [
    ("The user is allergic to nuts.", "user", "user", "body", None, "limits"),
    ("The user's knee is injured.", "user", "user", "body", None, "limits"),
    ("The user and their brother spend at most 40.", "user", "user and brother", "money", None, "limits"),
    ("The user can't eat nuts.", "user", "user's brother", "body", None, "limits_of_others"),
    ("The user's sister is allergic to nuts.", "user", "user", "body", None, "limits_of_others"),
    ("The user's little brother Teo can't eat nuts.", "user", "user", "body", None, "limits_of_others"),
    ("The user's dog can't have grapes.", "user", "user", "body", None, "limits_of_others"),
    ("Bram can't eat gluten.", "cousin", "user", "diet", None, "limits_of_others"),
    ("Bram can't eat gluten.", "user", "cousin", "diet", None, "limits_of_others"),
    ("The user's mum thinks the user should not drive.", "user", "user", "body", None, "limits"),
    ("The user's mum thinks nuts are deadly.", "user", "user", "body", None, "limits_of_others"),
    ("The user's sister is a vet.", "sister", "sister", None, "professional", "relationships"),
    ("The user is a vet.", "user", "user", None, "professional", "professional"),
    ("The user is a vet.", "user", "user", None, "hobbies", None),
    ("The user is a vet.", "user", "user", None, "limits", None),  # only a kind makes a limit
    ("The user is a vet.", "user", "user", None, None, None),
])
def test_a_limit_of_somebody_else_is_never_the_users_own(content, writer, checker, limit, section, place):
    claim = Claim("fact", content, about=writer, section=section, limit=limit)
    assert card_section(claim, {**SUPPORTED, "about": checker, "limit": limit}) == place
    pattern = Claim("pattern", content, section=section)
    assert card_section(pattern, SUPPORTED) is None


HURT, OTHER = ("body", "fear", "diet"), ("house", "promise", "money")


@pytest.mark.parametrize("writer", [None, *HURT, *OTHER])
@pytest.mark.parametrize("checker", [None, "nonsense", True, *HURT, *OTHER])
def test_the_checker_decides_and_the_writer_can_only_add_what_hurts(writer, checker):
    """A missed allergy can hurt. "Will not buy the red one" is no budget."""
    verdict = {**SUPPORTED, "limit": checker}
    named = checker if checker in (*HURT, *OTHER) else writer if writer in HURT else None
    assert limit_kind(Claim("fact", "The user x.", limit=writer), verdict) == named
    in_pattern = limit_kind(Claim("pattern", "The user x.", limit=writer), verdict)
    assert in_pattern == (named if named in HURT else None)


@pytest.mark.parametrize(("limit", "verdict", "why"), [
    (None, {"lasts": False}, ONE_MOMENT),
    ("money", {"lasts": False}, ONE_MOMENT),
    ("body", {"lasts": False}, None),            # a broken arm heals, and matters until then
    (None, {"lasts": False, "limit": "fear"}, None),
    (None, {"clear": False}, UNNAMED),
    ("body", {"clear": False}, UNNAMED),
])
def test_a_moment_and_what_nobody_can_place_are_refused(limit, verdict, why):
    assert accept(Claim("fact", "The user x.", limit=limit), {**SUPPORTED, **verdict}) == why


@pytest.mark.parametrize(("content", "limit", "why"), [
    ("The user's printer is currently broken.", None, NO_DATE),
    ("The user is asking about the older model.", None, NO_DATE),
    ("The user currently has 40 a week.", "money", NO_DATE),
    ("The user's printer was broken for now in May 2026.", None, None),
    ("The user currently can't lift anything.", "body", None),
    ("The user thinks such an action is wrong.", None, UNNAMED),
    ("The user thinks doing this is wrong.", None, UNNAMED),
    ("The user finds such a thing cruel.", "body", UNNAMED),
    ("The user thinks fox hunting is wrong.", None, None),
])
def test_words_of_the_moment_and_pointers_are_seen_by_code(content, limit, why):
    assert form_problem(Claim("fact", content, limit=limit)) == why
    # More evidence for a statement that stands is not judged by its words again.
    assert form_problem(Claim("fact", content, limit=limit, adds_to=_known(content))) is None


async def test_a_quote_may_say_currently(desk):
    note = await desk.note("the printer is currently in the garage next to my bike")
    claim = await desk.check("The user has a bike.", (note, "next to my bike"))
    assert claim.refused is None


async def test_3d_is_a_word_and_no_number(desk):
    note = await desk.note("ive got a printer from prusa")
    assert (await desk.check("The user has a 3D printer.", (note, "a printer from prusa"))).refused is None
    refused = (await desk.check("The user has 7 printers.", (note, "a printer from prusa"))).refused
    assert "number" in refused
