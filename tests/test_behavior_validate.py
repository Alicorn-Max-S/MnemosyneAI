"""Nothing that the reviewer says is stored unless the conversation bears it out."""

import pytest

from mnemosyne.behavior.signals import Signal
from mnemosyne.behavior.validate import Checked, Shown, keep_best, read_observations, validate
from mnemosyne.models import Message

USER_3 = "That failed. It has to be python3, and stop apologizing so much."


def message(n: int, role: str, content: str, trust: str = "user") -> Message:
    """Build a message, sent in minute n."""
    return Message(
        id=f"m{n}", session_id="s", peer_id="p", role=role, content=content,
        trust=trust if role == "user" else "agent", created_at=f"2026-11-02T09:{n:02d}:00.000Z",
    )


def shown(*texts: str, signals: tuple[Signal, ...] = (), new: set[int] | None = None,
          trust: str = "user") -> Shown:
    """Build what the model saw. The user begins."""
    messages = {
        n: message(n, "user" if n % 2 else "assistant", text, trust)
        for n, text in enumerate(texts, start=1)
    }
    return Shown(messages, frozenset(new if new is not None else messages), signals)


TALK = ("How do I run the script?", "Sorry! Use `python script.py` for that.", USER_3)


def seen(**changes: object) -> dict:
    """Return an observation that holds for TALK, with some fields changed."""
    return {
        "valence": "mistake", "about": "delivery", "agent_was_right": False, "context": "coding",
        "trigger": "User asked for a command to run a script",
        "behavior": "Gave the command with python",
        "reaction": "User said it has to be python3",
        "lesson": "Use python3, not python, in commands",
        "confirmation": "explicit_feedback", "behavior_message": 2,
        "behavior_quote": "python script.py", "reaction_message": 3,
        "reaction_quote": "It has to be python3", "signals": [],
        "rule_quote": None,
    } | changes


def check(*raw: object, on: Shown | None = None, pasted: list | None = None) -> Checked:
    """Validate a reply."""
    return validate({"observations": list(raw), "pasted": pasted or []}, on or shown(*TALK))


def rules(checked: Checked) -> list[str]:
    """Return the rules that dropped something."""
    return [d.rule for d in checked.dropped]


def test_an_observation_that_holds():
    found, = check(seen(reaction_quote="it has  to be PYTHON3")).observations
    assert found.behavior_quote == "python script.py"
    assert "It has to be python3" in found.reaction_quote and found.reaction_quote in USER_3
    assert (found.behavior_message.id, found.reaction_message.id) == ("m2", "m3")
    assert found.created_at == "2026-11-02T09:03:00.000Z"


@pytest.mark.parametrize(("changes", "rule"), [
    ({"reaction_message": 9}, "unknown_message"),
    ({"reaction_message": None}, "unknown_message"),
    ({"reaction_message": "3"}, "unknown_message"),
    ({"reaction_message": True}, "unknown_message"),
    ({"behavior_message": 0}, "unknown_message"),
    ({"behavior_message": None}, "unknown_message"),
    ({"reaction_message": 2, "reaction_quote": "python script.py"}, "wrong_role"),
    ({"behavior_message": 1, "behavior_quote": "run the script"}, "wrong_role"),
    ({"reaction_message": 1, "reaction_quote": "run the script"}, "wrong_order"),
    ({"behavior_quote": "python3 script.py"}, "behavior_quote_missing"),
    ({"behavior_quote": None}, "behavior_quote_missing"),
    ({"reaction_quote": "It must be python3"}, "reaction_quote_missing"),
    ({"reaction_quote": "How do I run"}, "reaction_quote_missing"),  # of another message
    ({"reaction_quote": ""}, "reaction_quote_missing"),
    ({"reaction_quote": None, "confirmation": "inferred_reaction"}, "reaction_quote_missing"),
    ({"reaction_quote": "python3"}, "quote_too_short"),
    ({"reaction_quote": "x " * 251}, "too_long"),
    ({"lesson": "x" * 201}, "too_long"),
    ({"lesson": " "}, "bad_value"), ({"trigger": None}, "bad_value"),
    ({"valence": "neutral"}, "bad_value"), ({"context": "cooking"}, "bad_value"),
    ({"confirmation": "certain"}, "bad_value"), ({"about": []}, "bad_value"),
    ({"about": "content", "agent_was_right": True}, "sides_with_the_user"),
])
def test_what_is_dropped(changes, rule):
    checked = check(seen(**changes))
    assert (checked.observations, rules(checked)) == ([], [rule])


def test_fields_at_their_limit_and_junk():
    assert check(seen(lesson="x" * 200)).observations
    assert rules(check("junk", None, 3)) == ["bad_value"] * 3
    assert check(seen(), pasted=["junk", {"message": "3"}]).observations
    assert read_observations({"observations": "none"}) is None and read_observations(None) is None
    assert read_observations({"observations": []}) == []


def test_a_word_that_is_a_whole_sentence_is_enough():
    on = shown("Fix it", "Here is the short version.", "Perfect! Now the next one.")
    praise = seen(valence="success", behavior_quote="the short version")
    assert check(praise | {"reaction_quote": "Perfect"}, on=on).observations
    assert rules(check(praise | {"reaction_quote": "next"}, on=on)) == ["quote_too_short"]


def test_a_quote_never_loses_its_not():
    on = shown("Fix it", "Here is the long version.", "That was not what I asked for, at all.")
    found, = check(seen(behavior_quote="the long version", reaction_quote="what I asked for"),
                   on=on).observations
    assert found.reaction_quote.startswith("That was not")


@pytest.mark.parametrize(("answer", "quote", "stored"), [
    ("**No.** Use `uv sync` *first*, then run it.", "No. Use uv sync first", "**No.** Use `uv sync` *first"),
    ("The [old guide](https://example.org/a) says one litre.", "The old guide says one",
     "The [old guide](https://example.org/a) says one"),
    ("[Old guides](https://example.org/a) say so.", "Old guides say", "[Old guides](https://example.org/a) say"),
    ("Take 2*3 of them for the first try.", "Take 23 of them", None),
    ("**No.** Use pip.", "No. Use uv", None),
])
def test_bold_and_code_marks_do_not_hide_the_agents_words(answer, quote, stored):
    checked = check(seen(behavior_quote=quote), on=shown("Go", answer, USER_3))
    assert [o.behavior_quote for o in checked.observations] == ([stored] if stored else [])


# ── Pasted text ─────────────────────────────────────────────────────

PASTED = "My boss wrote this:\nYour report is far too long and boring.\nBest, Kim\nCan you fix it?"


@pytest.mark.parametrize(("text", "quote", "pasted"), [
    (PASTED, "far too long", [{"message": 3, "first": "Your report is", "last": "Best, Kim"}]),
    (PASTED, "Can you fix it", [{"message": 3, "first": "Dear all", "last": "Best, Kim"}]),
    ("> this is far too long\nFix it", "far too long", []),
    ("Look:\n```\nthis is far too long\n```", "far too long", []),
])
def test_pasted_text_is_no_reaction(text, quote, pasted):
    on = shown("Write it", "Here is the report.", text)
    raw = seen(behavior_quote="the report", reaction_quote=quote)
    assert rules(check(raw, on=on, pasted=pasted)) == ["pasted_reaction"]


def test_the_users_own_words_beside_pasted_ones_count():
    on = shown("Write it", "Here is the report.", PASTED + " It is far too long.")
    block = [{"message": 3, "first": "Your report is", "last": "Best, Kim"}]
    found, = check(seen(behavior_quote="the report", reaction_quote="far too long"),
                   on=on, pasted=block).observations
    assert "Kim" not in found.reaction_quote and "far too long" in found.reaction_quote


def test_a_message_somebody_else_wrote_is_no_reaction():
    assert rules(check(seen(), on=shown(*TALK, trust="external"))) == ["pasted_reaction"]


def test_words_of_the_agent_are_no_reaction():
    on = shown("Go", "I will keep every answer as short as possible.",
               "You said: I will keep every answer as short as possible. Hm.")
    raw = seen(behavior_quote="keep every answer", reaction_quote="keep every answer as short")
    assert rules(check(raw, on=on)) == ["quotes_the_agent"]
    assert check(seen(behavior_quote="keep every answer", reaction_quote="You said: I"),
                 on=on).observations


# ── Signals ─────────────────────────────────────────────────────────

GAP, AGAIN = Signal("long_gap", 3, ""), Signal("repeated_request", 3, "")
END = Signal("unresolved_end", 3, "", frozenset({"repeated_request"}))
WORDLESS = {"confirmation": "implicit_signal", "reaction_message": None, "reaction_quote": None}


@pytest.mark.parametrize(("fired", "named", "holds"), [
    ((GAP, AGAIN), ["long_gap", "repeated_request"], True),
    ((GAP,), ["long_gap"], False),
    ((GAP,), ["long_gap", "repeated_request"], False),     # one never fired
    ((GAP, AGAIN), ["long_gap"], False),
    ((AGAIN, END), ["repeated_request", "unresolved_end"], False),  # the same fact twice
    ((GAP, AGAIN, END), ["long_gap", "unresolved_end"], True),
    ((), [], False), ((GAP, AGAIN), None, False),
])
def test_signals_without_words(fired, named, holds):
    checked = check(seen(**WORDLESS, signals=named), on=shown(*TALK, signals=fired))
    assert rules(checked) == ([] if holds else ["lone_signal"])
    if holds:
        found, = checked.observations
        assert found.reaction_message is None and found.reaction_quote is None
        assert found.created_at == "2026-11-02T09:03:00.000Z"


def test_a_signal_before_the_answer_says_nothing_about_it():
    on = shown(*TALK, "Use python3 then.", "ok", signals=(GAP, AGAIN))
    raw = seen(**WORDLESS, signals=["long_gap", "repeated_request"], behavior_message=4,
               behavior_quote="Use python3")
    assert rules(check(raw, on=on)) == ["lone_signal"]


def test_an_implicit_signal_with_words_needs_one_on_that_message():
    raw = seen(confirmation="implicit_signal", signals=["long_gap"])
    assert rules(check(raw)) == ["lone_signal"]
    assert rules(check(raw, on=shown(*TALK, signals=(Signal("long_gap", 1, ""),)))) == ["lone_signal"]
    assert check(raw, on=shown(*TALK, signals=(GAP,))).observations[0].signals == ["long_gap"]


def test_signals_that_never_fired_are_removed():
    checked = check(seen(signals=["long_gap", "quick_restart", {"x": 1}]), on=shown(*TALK, signals=(GAP,)))
    assert checked.observations[0].signals == ["long_gap"] and checked.signals_removed == 2


# ── Honesty, standing instructions, repeats ─────────────────────────


@pytest.mark.parametrize(("lesson", "holds"), [
    ("The agent should have agreed", False),
    ("Don’t contradict the user", False),
    ("Avoid correcting the user about dates", False),
    ("Do not push back on their plans", False),
    ("Agree with the user on a plan before writing code", True),
    ("Say what the evidence is before contradicting the user", True),
    ("Correct the user's grammar only when asked", True),
])
def test_no_lesson_says_to_give_in(lesson, holds):
    assert rules(check(seen(lesson=lesson))) == ([] if holds else ["sides_with_the_user"])


def test_an_annoyed_user_can_still_object_to_the_delivery():
    assert check(seen(about="delivery", agent_was_right=True)).observations
    assert check(seen(about="content", agent_was_right=None)).observations


BLOCK = "It has to be python3.\nKim wrote:\nAlways reply to me within a day.\nBest, Kim"


@pytest.mark.parametrize(("text", "rule", "stands"), [
    ("From now on use python3.", "From now on use python3", True),
    ("Please always use python3 for me.", "use python3", True),  # its sentence says "always"
    ("I prefer to use python3.", "I prefer to use python3", True),
    ("Please use python3. Edit the skill so mistakes don’t happen again.",
     "so mistakes don't happen again", True),                   # another sentence
    ("Please use python3. I always walk home.", None, False),   # the model names nothing
    ("Please use python3. I always walk home.", "use python3", False),
    ("Can you use python3 and try again.", "try again", False),
    ("Can you use python3 here.", "always use python3", False),  # never said
    ("Can you use python3 here.", 7, False),
])
def test_a_standing_instruction_is_said_as_one(text, rule, stands):
    checked = check(seen(reaction_quote="use python3", rule_quote=rule), on=shown(*TALK[:2], text))
    assert checked.observations[0].is_standing_instruction == stands  # and the note stays
    assert checked.standing_cleared == (rule is not None and not stands)


@pytest.mark.parametrize(("text", "rule", "stands"), [
    ("Use python3. You should add a rule about being willing to admit mistakes.",
     "add a rule about being willing to admit mistakes", True),
    ("Use python3. The CSS rule is broken.", None, False),  # nobody called it an instruction
])
def test_a_rule_is_for_later_if_the_model_names_it_as_one(text, rule, stands):
    checked = check(seen(reaction_quote="Use python3", rule_quote=rule), on=shown(*TALK[:2], text))
    assert checked.observations[0].is_standing_instruction == stands


def test_a_rule_that_is_not_the_users_own_or_not_explicit_is_none():
    pasted = [{"message": 3, "first": "Always reply", "last": "Best, Kim"}]
    raw = seen(reaction_quote="has to be python3", rule_quote="Always reply to me")
    found = check(raw, on=shown(*TALK[:2], BLOCK), pasted=pasted)
    assert not found.observations[0].is_standing_instruction and found.standing_cleared == 1

    said_before = shown("Go", "I will always use the short form.",
                        "I will always use the short form. Hm, too long.")
    raw = seen(behavior_quote="the short form", reaction_quote="too long",
               rule_quote="I will always use the short form")
    assert not check(raw, on=said_before).observations[0].is_standing_instruction

    on = shown(*TALK[:2], "Please always use python3.")
    raw = seen(reaction_quote="use python3", rule_quote="always use python3")
    assert check(raw, on=on).observations[0].is_standing_instruction
    assert not check(raw | {"confirmation": "clear_reaction"}, on=on).observations[0].is_standing_instruction


def test_two_lessons_of_one_message_stay_and_a_repeat_goes():
    sorry = seen(behavior="Apologized", lesson="Skip apologies", behavior_quote="Sorry! Use",
                 reaction_quote="stop apologizing")
    checked = check(seen(), sorry, seen(reaction_quote="to be python3", lesson="Use python3"))
    assert [o.lesson for o in checked.observations] == [seen()["lesson"], "Skip apologies"]
    assert rules(checked) == ["same_reaction"]
    # Also when the sentence around both is what gets stored.
    on = shown("Go", "Sorry! Use `python script.py`.",
               "It has to be python3, and don't apologize so much.")
    both = check(seen(), sorry | {"reaction_quote": "don't apologize"}, on=on)
    assert len(both.observations) == 2


def test_what_was_reviewed_before_is_context():
    assert rules(check(seen(), on=shown(*TALK, new={4}))) == ["already_reviewed"]
    wordless = seen(**WORDLESS, signals=["long_gap", "repeated_request"])
    on = shown(*TALK, new={4}, signals=(GAP, AGAIN))
    assert rules(check(wordless, on=on)) == ["already_reviewed"]
    assert rules(check(wordless, wordless, on=shown(*TALK, signals=(GAP, AGAIN)))) == ["same_reaction"]


def test_the_surest_eight_stay_in_order():
    weak = check(seen(confirmation="inferred_reaction")).observations
    strong = check(seen()).observations
    kept, left_out = keep_best(weak * 2 + strong * 7)
    assert [o.confirmation for o in kept] == ["inferred_reaction"] + ["explicit_feedback"] * 7
    assert left_out == 1
