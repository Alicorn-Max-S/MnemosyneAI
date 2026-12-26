"""The second look at an observation: is this really what the user said?

A genuine quote can still be misread. "Did you save it?" is a question and no complaint, and
code cannot tell. The model that wrote the note believes it, so another call sees only the
note, its quotes and the messages around them. It answers questions, and code decides.
"""

from collections.abc import Sequence
from dataclasses import replace

from mnemosyne.behavior.validate import Dropped, Observation, find_passage
from mnemosyne.config import BEHAVIOR_ASSISTANT_CHARS, BEHAVIOR_USER_CHARS
from mnemosyne.models import Message
from mnemosyne.utils.text import hide_forgotten, shorten

# Why an observation is dropped
NO_REACTION = "no_reaction"                  # a question, a yes, or what they had meant
NOT_THE_AGENTS_DOING = "not_the_agents_doing"
QUOTE_SHOWS_NOTHING = "quote_shows_nothing"
SAYS_MORE = "lesson_says_more"
MISSES_THE_POINT = "misses_the_point"
ONLY_THIS_CASE = "only_this_case"

# What the user can have done for a note to hold. Saying how they like it is worth as much
# as a complaint.
_IS = {"mistake": ("objects", "states"), "success": ("praises", "states")}


# How a model may write that a lesson adds nothing, instead of null.
_NOTHING = ("", "none", "null", "nothing", "no", "n/a")


def shown_text(message: Message) -> str:
    """Return a message as a model sees it, head and tail if it is long."""
    limit = BEHAVIOR_USER_CHARS if message.role == "user" else BEHAVIOR_ASSISTANT_CHARS
    return shorten(hide_forgotten(message.content), limit)


def to_check(messages: Sequence[Message], observations: Sequence[Observation]) -> dict:
    """Return what the second call sees of one conversation.

    That is each note, and of the conversation the request, the answer, the reaction, and
    what stands directly before and after the reaction.
    """
    place = {m.id: i for i, m in enumerate(messages)}
    around: set[int] = set()
    notes = []
    for n, item in enumerate(observations, start=1):
        at = place[item.behavior_message.id]
        said = item.reaction_message
        # Without words it is about what came last, up to the signal.
        end = place[said.id] if said is not None else max(
            i for i, m in enumerate(messages) if m.created_at <= item.created_at
        )
        asked = next((i for i in range(at - 1, -1, -1) if messages[i].role == "user"), at)
        around |= {asked, at, end - 1, end, end + 1}
        note = {
            "n": n, "kind": item.valence, "situation": item.trigger,
            "agent_did": item.behavior, "agent_message": at + 1, "agent_said": item.behavior_quote,
            "user_did": item.reaction, "user_message": end + 1, "user_said": item.reaction_quote,
            "lesson": item.lesson,
        }
        if item.is_elsewhere:
            note["is_elsewhere"] = True
        if said is None:
            note["signals"] = item.signals
        notes.append(note)
    return {
        "messages": [
            {"n": i + 1, "role": messages[i].role, "text": shown_text(messages[i])}
            for i in sorted(around) if 0 <= i < len(messages)
        ],
        "notes": notes,
    }


def recheck(
    reply: object, messages: Sequence[Message], observations: Sequence[Observation]
) -> tuple[list[Observation], list[Dropped]] | None:
    """Return the notes that the second call bears out, and the others with the reason.

    A note keeps its lesson as it was, or goes: nobody would check a new one. Only the
    agent's passage may be put right, because code can find it.

    Returns None if the reply leaves out a note. Then nothing is known about it.
    """
    listed = reply.get("checks") if isinstance(reply, dict) else None
    answers = {
        a["n"]: a for a in (listed if isinstance(listed, list) else [])
        if isinstance(a, dict) and type(a.get("n")) is int
    }
    if not all(n in answers for n in range(1, len(observations) + 1)):
        return None
    kept, dropped = [], []
    for n, item in enumerate(observations, start=1):
        found = item if answers[n].get("shown") is True else _with_passage(
            item, answers[n].get("better_quote"), messages
        )
        rule = _refusal(item, answers[n]) or (QUOTE_SHOWS_NOTHING if found is None else None)
        if rule is None:
            kept.append(found)
        else:
            dropped.append(Dropped(rule, {
                "observation": {
                    "valence": item.valence, "lesson": item.lesson,
                    "behavior_quote": item.behavior_quote, "reaction_quote": item.reaction_quote,
                }, "check": answers[n],
            }))
    return kept, dropped


def _refusal(item: Observation, answer: dict) -> str | None:
    """Return the rule by which a note goes, or None."""
    if answer.get("is") not in _IS[item.valence]:
        return NO_REACTION
    if answer.get("whose") != "agent":
        return NOT_THE_AGENTS_DOING
    if answer.get("is_the_point") is not True:
        return MISSES_THE_POINT
    if str(answer.get("adds") or "").strip(" .").casefold() not in _NOTHING:
        return SAYS_MORE
    if answer.get("helps_elsewhere") is not True:
        return ONLY_THIS_CASE
    return None


def _with_passage(
    item: Observation, quote: object, messages: Sequence[Message]
) -> Observation | None:
    """Return the note with the passage the user really spoke of, if it can be found.

    It is looked for in the answers before the reaction, the latest first.
    """
    end = item.reaction_message
    before = messages if end is None else messages[:[m.id for m in messages].index(end.id)]
    for message in reversed(before):
        if message.role == "assistant" and (text := find_passage(message.content, quote)):
            return replace(item, behavior_message=message, behavior_quote=text)
    return None
