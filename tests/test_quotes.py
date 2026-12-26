"""Finding a quote in its text, widening it where it would mislead, and its passage."""

import pytest

from mnemosyne.utils.quotes import (
    find_quote,
    find_quotes,
    opens_like_a_correction,
    passage_around,
    to_joints,
    widen_quote,
)
from mnemosyne.utils.text import head_and_tail, shorten, split_sentences


def _found(text: str, quote: str) -> str | None:
    span = find_quote(text, quote)
    return span and text[slice(*span)]


def _widened(text: str, quote: str) -> str:
    return text[slice(*widen_quote(text, *find_quote(text, quote)))]


def _passage(text: str, quote: str, **kwargs) -> str:
    return text[slice(*passage_around(text, *find_quote(text, quote), **kwargs))]


# ── Matching ────────────────────────────────────────────────────────


@pytest.mark.parametrize(("text", "quote", "stored"), [
    ("Well, I LOVE tea.", "i love tea", "I LOVE tea"),
    ("I  live\n in\tOslo", " I live in Oslo ", "I  live\n in\tOslo"),
    ("I live\u00a0here", "I live here", "I live\u00a0here"),
    ("I can’t eat “soft” cheese", "I can't eat \"soft\" cheese", "I can’t eat “soft” cheese"),
    ("I live in the Lange Straße 5", "Lange Strasse 5", "Lange Straße 5"),
    ("I live in the Lange Strasse 5", "Lange Straße 5", "Lange Strasse 5"),
    ("İstanbul is home", "i̇stanbul is home", "İstanbul is home"),
    ("Rent is $1400. My dog, 5, limps", "Rent is $1400", "Rent is $1400"),
    ("I said 'I love it' twice", "I love it", "I love it"),
    ("I run 5k. 3 times", "I run 5k", "I run 5k"),
    ("他说我住在柏林，很喜欢", "我住在柏林", "我住在柏林"),
])
def test_found_in_the_original_characters(text, quote, stored):
    assert _found(text, quote) == stored


@pytest.mark.parametrize(("text", "quote"), [
    ("Rent is $1400 now.", "Rent is $140"),
    ("Rent is $140.50 now.", "Rent is $140"),
    ("Rent is $1,400 now.", "Rent is $1"),
    ("It rose 5% this year", "It rose 5"),
    ("It was -5 outside", "5 outside"),
    ("We meet at 9:30", "We meet at 9"),
    ("I can eat nuts", "I can't eat nuts"),
    ("I can't eat nuts", "I can"),
    ("I can’t eat nuts", "I can"),
    ("I'm a non-smoker", "smoker"),
    ("I live in Birmingham", "ham"),
    ("I live in Birmingham", "I live in Birming"),
    ("I live in the Straße", "I live in the Stras"),
    ("My cafe\u0301 is open", "My cafe"),
    ("I love tea", "I love teas"),
    ("I love tea", ""),
    ("I love tea", " \n"),
])
def test_not_found(text, quote):
    assert find_quote(text, quote) is None


def test_every_place():
    text = "I love tea. Do I love tea? I love teas."
    assert find_quotes(text, "i love tea") == [(0, 10), (15, 25)]


# ── Widening ────────────────────────────────────────────────────────


@pytest.mark.parametrize(("text", "quote", "stored"), [
    ("I don't think I'm moving to Austin.", "I'm moving to Austin", "I don't think I'm moving to Austin."),
    ("My dad says the panel is full.", "the panel is full", "My dad says the panel is full."),
    ("Used to live in Berlin", "live in Berlin", "Used to live in Berlin"),
    ("I hate coffee. Actually no, I love it.", "I hate coffee", "I hate coffee. Actually no, I love it."),
    ("Hi. The blue one. No wait, the green one. Bye.", "the green one",
     "The blue one. No wait, the green one."),
    ("Hi. Red. No, blue. Actually, green.", "green", "Red. No, blue. Actually, green."),
    ("Hi. I hate tea. jk. Bye now.", "I hate tea", "I hate tea. jk."),
    ("I hate tea. I'm totally kidding.", "I hate tea", "I hate tea. I'm totally kidding."),
    ("I hate tea. Well, actually, I love it. Scratch that, I hate it.", "I hate tea",
     "I hate tea. Well, actually, I love it. Scratch that, I hate it."),
    ("Am I allergic to nuts?", "I allergic to nuts", "Am I allergic to nuts?"),
    ("I’m moving if they say yes.", "I’m moving", "I’m moving if they say yes."),
    ("I love the job, NOT", "I love the job", "I love the job, NOT"),
    ("I dont like that I work nights", "I work nights", "I dont like that I work nights"),
    ("I may move to Oslo", "move to Oslo", "I may move to Oslo"),
    ("I don't trust what Dr. Lee wrote", "Dr. Lee wrote", "I don't trust what Dr. Lee wrote"),
    ("Soy alérgica a las nueces, creo", "Soy alérgica a las nueces", "Soy alérgica a las nueces, creo"),
    ("Ich glaube, wir ziehen um. Bald.", "wir ziehen um", "Ich glaube, wir ziehen um."),
    ("Nie lubię kawy i to się nie zmieni", "lubię kawy", "Nie lubię kawy i to się nie zmieni"),
    ("他说我住在柏林，很喜欢。好", "我住在柏林", "他说我住在柏林，很喜欢。"),
    ("Hi.\nI won't eat:\n- ham\n- figs\nBye.", "figs", "I won't eat:\n- ham\n- figs"),
    ("I won't eat:\n1. ham\n2. figs\n3. nuts", "figs", "I won't eat:\n1. ham\n2. figs"),
    ("I won't eat\n* ham\n* figs", "ham", "I won't eat\n* ham"),
    ("I love:\nham and I like figs", "I like figs", "I love:\nham and I like figs"),
])
def test_a_quote_that_would_mislead_becomes_its_sentences(text, quote, stored):
    assert _widened(text, quote) == stored


@pytest.mark.parametrize(("text", "quote"), [
    ("I hate the gym. At least the one on 5th. The new place is great.", "I hate the gym"),
    ("I have a dog called Rex and I work nights", "I work nights"),
    ("We moved here in May and I love it", "I love it"),
    ("I don't drink. I have two cats and a dog.", "I have two cats"),
    ("I love the sea. No one came to my party", "I love the sea"),
])
def test_a_quote_that_stands_alone_stays_short(text, quote):
    assert _widened(text, quote) == quote


def test_of_a_sentence_without_end_only_the_part_around_is_taken():
    text = "I never " + "ramble on and " * 300 + "I like tea " + "and so it goes " * 300
    wide = _widened(text, "I like tea")
    assert "I like tea" in wide and 900 < len(wide) <= 1000


def test_openings_shared_with_message_search():
    for text in ("jk", "Anyway, kidding, I love it", "well, actually no", "oh wait, no, Tuesday", "No sorry, May"):
        assert opens_like_a_correction(text), text
    for text in ("Well done", "so no one told me", "but I like it", "Sorry about that"):
        assert not opens_like_a_correction(text), text


# ── Passages ────────────────────────────────────────────────────────


@pytest.mark.parametrize(("text", "quote", "passage"), [
    ("One is here. I run. Two is here. Three.", "I run", "One is here. I run. Two is here."),
    ("I run. Two is here. Three.", "I run", "I run. Two is here."),
    ("One. Two is here. I run", "I run", "Two is here. I run"),
    ("  I run a lot \n", "I run", "I run a lot"),
    ("I hate the gym. At least the one on 5th. The new place is great.", "I hate the gym",
     "I hate the gym. At least the one on 5th."),
    ("Hi. I hate coffee. Long story. It rained. Anyway, kidding, I love it. Bye.", "I hate coffee",
     "Hi. I hate coffee. Long story. It rained. Anyway, kidding, I love it."),
    ("I hate coffee. Long story. It rained. Anyway, kidding, I love it. Bye.", "I love it",
     "I hate coffee. Long story. It rained. Anyway, kidding, I love it. Bye."),
])
def test_passages(text, quote, passage):
    assert _passage(text, quote) == passage


def test_a_passage_keeps_to_its_limit_and_the_quote_whole():
    long = "word " * 30
    text = f"{long}before. I run. {long}after."
    passage = _passage(text, "I run", max_chars=100)
    assert passage.startswith("I run. word") and len(passage) <= 100
    assert set(passage.split()) <= set(text.split())  # cut between words
    passage = _passage(f"{long}I run {long}", "I run", max_chars=60)
    assert "I run" in passage and 40 <= len(passage) <= 60 and set(passage.split()) == {"word", "I", "run"}
    assert _passage(text, "I run", max_chars=3) == "I run"
    assert _passage(f"{long}before. I run.", "I run", max_chars=40).endswith("before. I run.")


# ── Sentences, and long texts ───────────────────────────────────────


@pytest.mark.parametrize(("text", "count"), [
    ("I saw Dr. Lee. She is kind.", 2), ("Fruit, e.g. figs. Yes.", 2),
    ("At 9 a.m. we left. Bye", 2), ("At 9 a.m. We left.", 2), ("Nuts etc. are out", 1),
    ("No. I love it", 2), ("a\nb", 2), ("Wait... what", 2),
])
def test_abbreviations_end_no_sentence(text, count):
    spans = split_sentences(text)
    assert len(spans) == count
    assert "".join(text[a:b] for a, b in spans) == text


def test_a_long_text_keeps_its_head_and_tail():
    text = " ".join(f"w{i}" for i in range(500))
    (a, b), (c, d) = head_and_tail(text, 300)
    assert (a, d) == (0, len(text)) and b < c
    short = shorten(text, 300)
    assert len(short) <= 300 and "[…]" in short and set(short.split()) - {"[…]"} <= set(text.split())
    assert shorten(short, 300) == short and shorten("abc", 300) == "abc"
    assert len(shorten("x" * 500, 300)) <= 300


# ── Links at the edges of a widened quote ───────────────────────────

_URL = "https://shop.example/item?id=1&hash=" + "x" * 80


@pytest.mark.parametrize(("text", "quote", "kept"), [
    # "maybe" widens each of them to its sentence.
    (f"Maybe this lamp is mine {_URL}", "this lamp is mine", "Maybe this lamp is mine"),
    (f"Maybe this lamp is mine {_URL} www.b.example/2.", "this lamp is mine", "Maybe this lamp is mine"),
    (f"{_URL} maybe this lamp is mine", "this lamp is mine", "maybe this lamp is mine"),
    (f"Maybe this lamp is mine ({_URL}).", "this lamp is mine", "Maybe this lamp is mine"),
    (f"Maybe this lamp is mine <{_URL}>", "this lamp is mine", "Maybe this lamp is mine"),
    # The bracket opened before the link, and the note would end in an open one.
    (f"Maybe this lamp is mine (see {_URL})", "this lamp is mine", f"Maybe this lamp is mine (see {_URL})"),
    # A note is one piece of the message, so a link in the middle stays.
    (f"This lamp {_URL} is maybe mine", "This lamp", f"This lamp {_URL} is maybe mine"),
    # The model chose it.
    (f"Maybe my shop is {_URL}", f"my shop is {_URL}", f"Maybe my shop is {_URL}"),
    # What changes the meaning stays, on either side of the link.
    (f"This lamp is mine {_URL} not", "This lamp is mine", f"This lamp is mine {_URL} not"),
    (f"This lamp is mine, not {_URL}", "This lamp is mine", "This lamp is mine, not"),
    (f"Not {_URL} this lamp is mine", "this lamp is mine", f"Not {_URL} this lamp is mine"),
    (f"{_URL} not this lamp, the other is mine", "the other is mine", "not this lamp, the other is mine"),
    # Nothing was widened, so nothing is cut.
    (f"I have a lamp at home and I like it {_URL}", "I have a lamp", "I have a lamp"),
])
def test_a_link_at_the_edge_is_left_out(text, quote, kept):
    assert _widened(text, quote) == kept
    # Widening what was kept changes nothing: a note is not taken for outdated later.
    assert _widened(text, kept) == kept


@pytest.mark.parametrize(("text", "quote", "whole"), [
    ("Hi. Please make sure I did the backup. Bye.", "I did the backup", "Please make sure I did the backup."),
    ("I have a dog and I work nights.", "I work nights", "I work nights"),
    ("I have a dog and I work nights.", "I have a dog", "I have a dog"),
    ("I'm in Rome for work and I have a cat.", "I'm in Rome", "I'm in Rome for work"),
    ("I need a van under $1,500 by 9:30.", "I need a van", "I need a van under $1,500 by 9:30."),
    ("I'm vegan, I love figs.", "I love figs", "I love figs"),
    ("I love figs when they are ripe.", "I love figs", "I love figs when they are ripe."),
    ("Remind Tom that I moved to Rome last May.", "I moved to Rome",
     "Remind Tom that I moved to Rome last May."),
    ("Also I row.", "I row", "I row"),
    ("Oh, btw I row!", "I row", "I row"),
    ("Food: I hate figs", "I hate figs", "I hate figs"),
    ("I row on lakes https://a.example/x", "I row on lakes", "I row on lakes"),
])
def test_a_quote_ends_where_its_sentence_can_be_cut(text, quote, whole):
    assert text[slice(*to_joints(text, *find_quote(text, quote)))] == whole
