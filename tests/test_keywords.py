"""Tests for turning a question into an FTS5 query."""

import pytest

from mnemosyne.retrieval.keywords import build_fts_query


@pytest.mark.parametrize(("question", "query"), [
    ("What does my sister do for a living?", '"sister" OR "living"'),
    ("When is Will's birthday?", '"will" OR "birthday"'),
    ("Where’s Anna's car? I don't know", '"anna" OR "car" OR "know"'),
    ("rent, Rent and RENT", '"rent"'),
    ("Who am I?", ""),
    ("", ""),
    ("?! 🙂", ""),
])
def test_build(question, query):
    assert build_fts_query(question) == query


@pytest.mark.parametrize("question", [
    'the "rent" AND (cats OR NOT dogs)', "rent NEAR(a, 2) content:x *", "O'Brien's rent",
    "_ rent __", "rent^2 -5 {rent}", "rent " + " ".join(f"word{i}" for i in range(5000)),
])
async def test_any_text_is_a_valid_query(store, question):
    peer = await store.create_peer("me")
    note = await store.create_note(peer.id, "The rent is due")
    assert await store.fts_search_ranked(build_fts_query(question), peer.id) == [note.id]
