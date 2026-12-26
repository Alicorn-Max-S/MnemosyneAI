"""The Extractor picks quotes and the Scorer labels them, over a scripted chat API."""

import asyncio
import json
from dataclasses import replace
from datetime import datetime
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import httpx
import pytest

from mnemosyne.config import EXTRACT_MAX_CHARS, FORGOTTEN_CHAR, REPLY_MAX_CHARS
from mnemosyne.llm.usage import count_tokens
from mnemosyne.pipeline.deriver import Deriver, DeriverAPIError, DeriverParseError, SplitDeriver, VerbatimDeriver
from mnemosyne.pipeline.extraction import Extraction, Source, Turn
from tests.fakes import extracted

SENT = datetime(2026, 12, 25, 14, 5, tzinfo=ZoneInfo("America/Los_Angeles"))


def _source(text: str, *turns: tuple[str, str]) -> Source:
    """A message sent on Friday 25 December 2026, after some earlier turns."""
    return Source(text, SENT, tuple(
        Turn(f"t{n}", role, content) for n, (role, content) in enumerate(turns, start=1)
    ))


def _reply(content: object, status: int = 200) -> httpx.Response:
    body = {"choices": [{"message": {"content": json.dumps(content)}}]}
    return httpx.Response(status, json=body if status == 200 else {"error": "mock"})


@pytest.fixture
def ask(monkeypatch):
    """Run the Extractor on scripted replies; returns its result and the requests sent."""
    monkeypatch.setattr("mnemosyne.pipeline.deriver.asyncio.sleep", AsyncMock())

    async def _ask(source: Source, *replies: object) -> tuple[Extraction, list[list[dict]]]:
        deriver = Deriver(api_key="k", base_url="https://test.example.com/v1")
        deriver._client.post = AsyncMock(side_effect=[
            r if isinstance(r, httpx.Response) else _reply(r) for r in replies
        ])
        result = await deriver.extract(source)
        assert deriver._client.post.call_count == len(replies)
        return result, [c.kwargs["json"]["messages"] for c in deriver._client.post.call_args_list]
    return _ask


def _texts(source: Source, result: Extraction) -> list[str]:
    return [source.text[e.start:e.end] for e in result.excerpts]


def _quote(n: int, quote: str | None, **fields) -> dict:
    return {"n": n, "quote": quote, **fields}


# ── What is asked ───────────────────────────────────────────────────


async def test_the_prompt_holds_time_turns_and_message(ask):
    source = _source("I like tea", ("user", "x" * 2000), ("assistant", "Tea or coffee?"))
    _, ((system, user),) = await ask(source, {"notes": []})
    assert "character by character" in system["content"]
    text = user["content"]
    assert "<sent>Friday 25 December 2026, 14:05 (America/Los_Angeles)</sent>" in text
    assert '<turn n="2" role="assistant">Tea or coffee?</turn>' in text
    assert "<user_message>\nI like tea\n</user_message>" in text
    assert "x" * 1501 not in text


async def test_a_long_message_is_shown_in_part_and_matched_in_full(ask):
    text = "I like tea. " + "blah " * 5000 + ". My middle name is Joy. " + "blah " * 5000 + ". I like jam."
    source = _source(text)
    result, ((_, user),) = await ask(source, {"notes": [
        _quote(1, "I like jam"), _quote(2, "My middle name is Joy"),
    ]})
    assert len(user["content"]) < EXTRACT_MAX_CHARS + 1000
    assert "[…]" in user["content"] and "Joy" not in user["content"]
    assert _texts(source, result) == ["My middle name is Joy", "I like jam"]


async def test_title_and_reply_are_hints_around_the_message(ask):
    source = replace(_source("Find me a kettle"), title="Kettles",
                     reply=Turn("r", "assistant", f"The Boilo.{FORGOTTEN_CHAR * 9}" + "x" * 9000))
    _, ((_, user),) = await ask(source, {"notes": []})
    text = user["content"]
    assert text.index("<title>Kettles</title>") < text.index("<user_message>") < text.index("<reply>")
    assert FORGOTTEN_CHAR not in text and len(text) < REPLY_MAX_CHARS + 500


# ── What came of a request ──────────────────────────────────────────


@pytest.mark.parametrize(("fields", "outcome", "dropped"), [
    ({"request": True, "outcome": "I'd take the Boilo at $30."}, "I'd take the Boilo at $30.", 0),
    ({"request": True, "outcome": "The Boilo is best."}, None, 1),  # not its words
    ({"request": True, "outcome": "word " * 80}, None, 1),  # too long
    ({"request": True, "outcome": None}, None, 0),
    ({"request": False, "outcome": "I'd take the Boilo at $30."}, None, 0),
])
async def test_an_outcome_is_the_exact_words_of_the_reply(ask, fields, outcome, dropped):
    text = "Find me a kettle under $40."
    reply = Turn("r", "assistant", "Three fit. I'd take the Boilo at $30. " + "word " * 80)
    result, _ = await ask(
        replace(_source(text), reply=reply), {"notes": [_quote(1, text, **fields)]}
    )
    (note,) = result.excerpts
    assert (note.outcome_quote, note.outcome_message_id) == (outcome, outcome and "r")
    assert result.dropped_outcomes == dropped


async def test_without_a_reply_there_is_no_outcome(ask):
    result, _ = await ask(_source("Find me a kettle."), {"notes": [
        _quote(1, "Find me a kettle.", request=True, outcome="The Boilo.")]})
    assert result.excerpts[0].outcome_quote is None and result.dropped_outcomes == 1


async def test_the_sentences_of_one_request_are_one_note(ask):
    text = "Find me a desk. It has to fit a small flat. I like tea. I like jam."
    source = replace(_source(text), reply=Turn("r", "assistant", "Take the Nook."))
    result, _ = await ask(source, {"notes": [
        _quote(1, "Find me a desk.", request=True),
        _quote(2, "It has to fit a small flat.", request=True, alone=False, outcome="Take the Nook."),
        _quote(3, "I like tea."), _quote(4, "I like jam."),
    ]})
    assert _texts(source, result) == [
        "Find me a desk. It has to fit a small flat.", "I like tea.", "I like jam."]
    assert result.excerpts[0].outcome_quote == "Take the Nook."


# ── What nobody could understand ────────────────────────────────────


@pytest.mark.parametrize(("text", "note", "is_kept"), [
    ("The blue one is much louder than I thought.", {}, False),
    ("The blue one is much louder than I thought.",
     {"clear": "The blue kettle is much louder than I thought."}, True),
    ("The blue one is much louder than I thought.",
     {"context": {"turn": 1, "quote": "How is the blue kettle?"}}, False),
    ("half past six", {"context": {"turn": 1, "quote": "How is the blue kettle?"}}, True),
    ("half past six", {}, False),
])
async def test_what_says_nothing_by_itself_needs_help(ask, text, note, is_kept):
    source = _source(text, ("assistant", "How is the blue kettle?"))
    result, _ = await ask(source, {"notes": [_quote(1, text, alone=False, **note)]})
    assert (len(result.excerpts), result.dropped_vague) == ((1, 0) if is_kept else (0, 1))


# ── Quotes that fail ────────────────────────────────────────────────


async def test_a_paraphrase_is_asked_for_again(ask):
    source = _source("my knee's been off since the race. I like tea.")
    result, (_, second) = await ask(
        source,
        {"notes": [_quote(1, "User injured their knee"), _quote(2, "I like tea")]},
        {"notes": [_quote(1, "my knee's been off since the race")]},
    )
    assert _texts(source, result) == ["my knee's been off since the race", "I like tea"]
    assert (result.failed_quotes, result.fell_back) == (1, False)
    assert [m["role"] for m in second] == ["system", "user", "assistant", "user"]
    assert '1: "User injured their knee"' in second[-1]["content"]
    assert "I like tea" not in second[-1]["content"]


@pytest.mark.parametrize("again", [
    [_quote(1, "User hurt their knee")], [], [_quote(7, "I like tea")], [_quote(1, 5)],
])
async def test_the_whole_message_is_kept_when_it_fails_again(ask, again):
    source = _source("my knee's been off. I like tea.")
    result, _ = await ask(
        source,
        {"notes": [_quote(1, "User injured their knee"), _quote(2, "I like tea")]},
        {"notes": again},
    )
    assert result.fell_back
    assert _texts(source, result) == ["I like tea", source.text]


async def test_a_quote_the_model_takes_back_is_no_failure(ask):
    source = _source("I like tea.")
    result, _ = await ask(
        source,
        {"notes": [_quote(1, "User is British"), _quote(2, "I like tea")]},
        {"notes": [_quote(1, None)]},
    )
    assert _texts(source, result) == ["I like tea"] and not result.fell_back


async def test_a_long_message_falls_back_in_pieces(ask):
    text = " ".join(f"This is sentence number {i}." for i in range(100))
    source = _source(text)
    result, _ = await ask(source, {"notes": [_quote(1, "nope")]}, {"notes": []})
    texts = _texts(source, result)
    assert len(texts) == 3 and all(len(t) <= 1000 and t.endswith(".") for t in texts)
    assert " ".join(texts) == text


# ── Pasted text ─────────────────────────────────────────────────────

_PASTE = "I'm a rep.\nShares fell. I am confident, she said. The end.\nIt worries me."
_BLOCK = {"n": 1, "first": "Shares fell", "last": "The end."}


async def test_pasted_text_never_becomes_a_note(ask):
    source = _source(_PASTE)
    result, _ = await ask(source, {
        "pasted": [_BLOCK],
        "notes": [_quote(1, "I am confident"), _quote(2, "It worries me")],
    })
    assert _texts(source, result) == ["It worries me"] and result.dropped_as_pasted == 1
    assert source.text[slice(*result.excerpts[0].passage)] == "It worries me."

    result, _ = await ask(source, {"pasted": [_BLOCK], "notes": [_quote(1, "x y")]}, {"notes": []})
    assert _texts(source, result) == ["I'm a rep.", "It worries me."] and result.fell_back


async def test_an_unknown_block_is_asked_for_and_else_nothing_is_kept_whole(ask):
    source = _source(_PASTE)
    wrong = {"pasted": [{**_BLOCK, "last": "Fin."}], "notes": [_quote(1, "x y"), _quote(2, "It worries me")]}
    result, (_, second) = await ask(source, wrong, {"pasted": [_BLOCK], "notes": []})
    assert '"last": "Fin."' in second[-1]["content"]
    assert _texts(source, result) == ["It worries me", "I'm a rep."]

    result, _ = await ask(source, wrong, {"notes": []})
    assert _texts(source, result) == ["It worries me"] and not result.fell_back

    withdrawn = {"pasted": [{"n": 1, "first": None}], "notes": []}
    result, _ = await ask(source, wrong, withdrawn)
    assert result.fell_back and source.text in _texts(source, result)


# ── The Scorer ──────────────────────────────────────────────────────


async def _score(source: Source, *quotes: str, reply: object) -> tuple[list[dict], list[dict]]:
    extraction = await SplitDeriver(_Fixed(quotes), None).extract(source)
    deriver = Deriver(api_key="k", base_url="https://test.example.com/v1")
    deriver._client.post = AsyncMock(return_value=_reply(reply))
    labels = await deriver.score(source, extraction.excerpts)
    messages = deriver._client.post.call_args.kwargs["json"]["messages"]
    return labels, json.loads(messages[-1]["content"])


class _Fixed:
    def __init__(self, quotes: tuple[str, ...]) -> None:
        self._quotes = quotes

    async def extract(self, source: Source) -> Extraction:
        return extracted(source, *self._quotes)


async def test_labels_come_back_by_number(ask):
    source = _source("I like tea. My cat has a cold.")
    labels, sent = await _score(source, "I like tea", "My cat has a cold", reply={"labels": [
        {"n": 2, "text": "The user's cat is dying", "when": "Matters when b"},
        {"n": "1", "when": "Matters when a"}, {"n": 9}, "junk",
    ]})
    assert [label["when"] for label in labels] == ["Matters when a", "Matters when b"]
    assert sent[0] == {"n": 1, "quote": "I like tea", "passage": "I like tea. My cat has a cold."}


async def test_a_skipped_note_gets_no_labels_and_none_at_all_raises():
    source = _source("I like tea. My cat has a cold.")
    labels, _ = await _score(source, "I like tea", "My cat has a cold", reply={"labels": [{"n": 2, "tags": []}]})
    assert labels == [{}, {"n": 2, "tags": []}]
    for useless in ({"labels": []}, {"labels": [{"n": 5}]}, {"labels": [{"text": "I like tea"}]}, {}):
        with pytest.raises(DeriverParseError):
            await _score(source, "I like tea", reply=useless)


async def test_nothing_to_score_makes_no_call():
    deriver = Deriver(api_key="k", base_url="https://test.example.com/v1")
    deriver._client.post = AsyncMock()
    assert await deriver.score(_source("hi"), []) == []
    deriver._client.post.assert_not_called()


# ── The API ─────────────────────────────────────────────────────────


async def test_a_busy_provider_is_asked_again(ask):
    result, _ = await ask(_source("I like tea"), _reply({}, 429), {"notes": [_quote(1, "I like tea")]})
    assert len(result.excerpts) == 1


async def test_garbage_raises_so_that_the_message_is_retried(ask):
    garbage = httpx.Response(200, json={"choices": [{"message": {"content": "not json {{"}}]})
    with pytest.raises(DeriverParseError):
        await ask(_source("I like tea"), garbage, garbage)


async def test_verbatim_keeps_everything():
    source = _source("  Am I? Kidding.\n")
    result = await VerbatimDeriver().extract(source)
    assert _texts(source, result) == [source.text]


async def test_a_reply_that_never_ends_is_given_up():
    """Bytes keep coming, so no single read takes too long."""
    asked = 0

    async def _drip(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal asked
        asked += 1
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\n")
        try:
            while True:
                writer.write(b" ")
                await writer.drain()
                await asyncio.sleep(0.02)
        except ConnectionError:
            writer.close()

    server = await asyncio.start_server(_drip, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    deriver = Deriver(api_key="k", base_url=f"http://127.0.0.1:{port}", timeout=0.2)
    with pytest.raises(DeriverAPIError):
        await deriver.call_json([], 0.0, max_retries=2, retry_delays=[0.0])
    assert asked == 2
    await deriver.close()
    server.close()


# ── The second look at a refused clear version ──────────────────────


_YES = {"filled": {}, "else": None, "right": True, "adds": None, "loses": None, "speaker": "user"}


async def _checked(text: str, notes: list[dict], *answers: object, turns=()) -> tuple[Extraction, list]:
    """Run both models on scripted replies. Returns the result and what the checker was asked."""
    extractor, checker = (Deriver(api_key="k", base_url="https://test.example.com/v1") for _ in "ab")
    extractor._client.post = AsyncMock(return_value=_reply({"notes": notes}))
    checker._client.post = AsyncMock(side_effect=[
        a if isinstance(a, httpx.Response) else _reply(a) for a in answers
    ])
    result = await SplitDeriver(extractor, checker).extract(_source(text, *turns))
    calls = checker._client.post.call_args_list
    return result, [c.kwargs["json"] for c in calls]


_ZYRTEC = [_quote(1, "it is Zyrtec", alone=False, clear="My medication is Zyrtec")]


async def test_a_right_version_with_a_new_word_is_kept():
    result, (asked,) = await _checked(
        "it is Zyrtec", _ZYRTEC, {"checks": [{"n": 1, **_YES}]}, turns=[("assistant", "What do you take?")],
    )
    assert [e.clear for e in result.excerpts] == ["My medication is Zyrtec"]
    assert (result.dropped_refused, result.dropped_vague) == (0, 0)
    assert asked["temperature"] == 0
    shown = asked["messages"][1]["content"]
    assert "What do you take?" in shown and "My medication is Zyrtec" in shown


@pytest.mark.parametrize("answer", [
    {"right": False}, {"else": "my son"}, {"adds": "a reason"}, {"loses": "if it rains"},
    {"speaker": "other"}, {"right": None}, {"right": "true"},
])
async def test_a_version_with_anything_against_it_goes(answer):
    result, _ = await _checked("it is Zyrtec", _ZYRTEC, {"checks": [{"n": 1, **_YES, **answer}]})
    assert result.excerpts == [] and (result.dropped_refused, result.dropped_vague) == (1, 0)


async def test_an_answer_that_is_left_out_speaks_against_it():
    missing = {k: v for k, v in _YES.items() if k != "loses"}
    result, _ = await _checked("it is Zyrtec", _ZYRTEC, {"checks": [{"n": 1, **missing}]})
    assert result.excerpts == []


async def test_one_call_for_all_versions_and_none_without_any():
    text = "it is Zyrtec. it is a kayak. I like tea."
    result, asked = await _checked(text, [
        *_ZYRTEC, _quote(2, "it is a kayak", alone=False, clear="My boat is a kayak"), _quote(3, "I like tea"),
    ], {"checks": [{"n": 2, **_YES}, {"n": 1, **_YES, "right": False}]})
    assert len(asked) == 1 and _texts(_source(text), result) == ["it is a kayak", "I like tea"]
    result, asked = await _checked("I like tea", [_quote(1, "I like tea")])
    assert asked == [] and len(result.excerpts) == 1


async def test_a_note_that_is_clear_enough_stays_without_a_wrong_version():
    notes = [_quote(1, "it is Zyrtec", clear="My medication is Zyrtec")]
    for right, clear in ((True, "My medication is Zyrtec"), (False, None)):
        result, _ = await _checked("it is Zyrtec", notes, {"checks": [{"n": 1, **_YES, "right": right}]})
        assert [e.clear for e in result.excerpts] == [clear]


@pytest.mark.parametrize(("quote", "clear"), [
    ("I can't use it", "I can use my kayak"), ("If it rains I take it", "I take my umbrella"),
    ("it costs 40", "My kayak costs 50"), ("maybe it is Zyrtec", "My medication is Zyrtec"),
])
async def test_code_keeps_its_veto(quote, clear):
    result, asked = await _checked(quote, [_quote(1, quote, alone=False, clear=clear)])
    assert asked == [] and result.excerpts == [] and result.dropped_refused == 1


async def test_a_failed_check_is_no_no():
    with pytest.raises(DeriverAPIError):
        await _checked("it is Zyrtec", _ZYRTEC, httpx.Response(400, json={"error": "mock"}))


_THREE = [
    *_ZYRTEC, _quote(2, "it is a kayak", alone=False, clear="My boat is a kayak"), _quote(3, "I like tea"),
]


async def test_a_version_left_out_is_asked_about_once_more():
    text = "it is Zyrtec. it is a kayak. I like tea."
    result, asked = await _checked(
        text, _THREE, {"checks": [{"n": 1, **_YES}]}, {"checks": [{"n": 1, **_YES}]},
    )
    assert _texts(_source(text), result) == ["it is Zyrtec", "it is a kayak", "I like tea"]
    assert "My medication" not in asked[1]["messages"][1]["content"]  # that one has its answer


@pytest.mark.parametrize("useless", [{"checks": [{"n": 7, **_YES}]}, {"checks": "yes"}, {}, {"checks": []}])
async def test_without_any_answer_only_that_note_is_lost(useless):
    text = "it is Zyrtec. it is a kayak. I like tea."
    result, asked = await _checked(text, _THREE, {"checks": [{"n": 1, **_YES}]}, useless)
    assert len(asked) == 2 and result.dropped_refused == 1
    assert _texts(_source(text), result) == ["it is Zyrtec", "I like tea"]
    result, asked = await _checked(text, _THREE, useless, useless)
    assert _texts(_source(text), result) == ["I like tea"] and result.dropped_refused == 2


# ── What it costs ───────────────────────────────────────────────────


def _paid(content: object, sent: object, received: object) -> httpx.Response:
    """A reply with what the provider says it used."""
    text = content if isinstance(content, str) else json.dumps(content)
    return httpx.Response(200, json={
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": sent, "completion_tokens": received},
    })


async def test_tokens_are_counted_per_job_also_of_a_useless_reply(monkeypatch):
    monkeypatch.setattr("mnemosyne.pipeline.deriver.asyncio.sleep", AsyncMock())
    one = Deriver(api_key="k", base_url="https://test.example.com/v1")
    one._client.post = AsyncMock(side_effect=[
        _paid("no JSON", 100, 7), _paid({"notes": _ZYRTEC}, 100, 20),
        _paid({"checks": [{"n": 1, **_YES}]}, 50, 5), _paid({"labels": [{"n": 1}]}, None, 9),
    ])
    both, source = SplitDeriver(one, one), _source("it is Zyrtec")
    with count_tokens() as used:
        await both.score(source, (await both.extract(source)).excerpts)
    assert used.jobs == {"extract": [2, 200, 27], "check": [1, 50, 5], "score": [1, 0, 9]}
    assert str(used).startswith("extract 2 calls 200 in 27 out, check 1 call 50 in 5 out")


async def test_messages_read_at_once_are_counted_apart():
    async def _one(tokens: int) -> dict:
        client = Deriver(api_key="k", base_url="https://test.example.com/v1")
        client._client.post = AsyncMock(return_value=_paid({"notes": []}, tokens, 1))
        with count_tokens() as used:
            await asyncio.gather(client.extract(_source("a")), client.extract(_source("b")))
            return used.jobs
    assert await asyncio.gather(_one(1), _one(5)) == [{"extract": [2, 2, 2]}, {"extract": [2, 10, 2]}]
