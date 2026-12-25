"""Ranking with the real embedder and ColBERT on a store of about 120 notes.

Fakes cannot show these problems: they come from how close together the real
models put their scores. Needs both models from Hugging Face or its cache.
"""

import asyncio
import shutil
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from mnemosyne.api.memory_api import MemoryAPI
from mnemosyne.intelligence.reranker import ColBERTReranker
from mnemosyne.intelligence.tokens import store_note_tokens
from mnemosyne.retrieval.scorer import compute_importance
from mnemosyne.vectors.embedder import Embedder

# Each fact with a question a person would ask to get it back.
FACTS = [
    ("My sister works as a vet in Porto", "What does my sister do for a living?"),
    ("I'm allergic to peanuts", "Which foods am I allergic to?"),
    ("My landlord raised the rent to $1400 a month", "How much rent do I pay each month?"),
    ("We named our new puppy Biscuit", "What is the name of my puppy?"),
    ("I parked the car on level three of the airport garage", "Where did I park the car?"),
    ("My flight to Lisbon leaves on Friday at noon", "When does my flight leave?"),
    ("I play the cello in a community orchestra", "Which instrument do I play?"),
    ("My dentist is Dr. Okafor on Maple Street", "Who is my dentist?"),
    ("The wifi password at the cabin is on the fridge", "Where can I find the wifi password?"),
    ("I'm writing my thesis on coral reefs", "What is my thesis about?"),
]

UNRELATED = """\
The kitchen tap has started dripping again
I bought a green raincoat at the flea market
The new bakery on the corner opens at seven
I finished the crossword before breakfast
My neighbour is repainting his fence blue
The washing machine makes a grinding noise
I want to learn how to make sourdough
The library extended its opening hours
I lost one of my gloves on the tram
The meeting with the design team went well
I prefer tea over coffee in the afternoon
The upstairs lamp needs a new bulb
I watched a documentary about volcanoes
Our bowling team finished second
The tomatoes on the balcony are finally ripe
I returned the blender because it was broken
The bus was twenty minutes late this morning
I am trying to drink more water
The office moved to the fourth floor
I repaired the zip on my backpack
My cousin is training for a triathlon
The museum has a new exhibition on maps
I burned the rice last night
The gym is closed for renovation
I like long train rides
The printer is out of blue ink
We had a picnic by the river
I am reading a novel set in Iceland
The heating broke during the coldest week
I planted basil and mint on the windowsill
The team chose a new project tracker
I sold my old bicycle
The cinema shows classics on Mondays
I keep forgetting to call the bank
Our hiking group meets twice a month
The mirror in the hallway is cracked
I made lentil soup for the whole week
The elevator is being inspected
I signed up for a pottery workshop
The new keyboard is much quieter
I dropped my phone but it still works
The farmers market moved to the square
I would like to visit New Zealand someday
My watch needs a new battery
The storm knocked over the garden shed
I started using a paper planner
The soup at that cafe is too salty
I cleaned out the garage on Saturday
The project deadline moved to March
I cannot stand the smell of lavender
The curtains arrived in the wrong colour
I run three times a week before work
The choir is looking for more tenors
I found an old postcard in a book
The oven takes ages to heat up
I cancelled my newspaper subscription
The swimming pool reopens in June
I am knitting a scarf for winter
The client asked for a shorter report
I bought tickets for the jazz festival
My uncle collects antique clocks
The sofa is more comfortable than it looks
I switched to a standing desk
The road to the lake is closed
I always forget where the scissors are
The new intern started on Tuesday
I tried rock climbing for the first time
The cheese shop gives free samples
I need to renew my passport
Our street gets very icy in January
I fixed the squeaky door with oil
The podcast about ancient Rome is excellent
I spilled juice on the carpet
The school play was funnier than expected
I am saving for a new laptop
The coffee machine at work is broken
I walked to the lighthouse and back
My grandmother taught me to play chess
The parcel was delivered to the wrong house
I prefer window seats
The garden needs weeding
I cooked paella for six people
The city is building a new bridge
I changed the strings on the guitar
The supermarket stopped selling my favourite yoghurt
I took a photo of a kingfisher
The training course lasts two days
I organised the bookshelf by colour
The attic is full of old magazines
I slept badly because of the wind
The new manager likes short meetings
I ordered a desk lamp online
The ferry was cancelled due to fog
I am learning basic sign language
The pancakes turned out perfectly
I forgot my umbrella at the office
The ceiling fan wobbles at full speed
I volunteered at the food bank
The marathon route passes our building
I replaced the batteries in the smoke alarm
The comedy show was sold out
I painted the bedroom light grey
The quarterly numbers look better than last year
I enjoy sketching old buildings
The drawer in the kitchen is stuck
I joined a book club downtown
The snow melted before the weekend
I am trying to cut down on sugar
The tram stop moved across the road
The neighbours are planning a street party
I left a review for the hotel
The fence around the park was painted green
I am sorting my old photographs
The bakery ran out of rye bread
I set two alarms every morning
The lift in the station is out of order
I backed up my photos to an external drive""".splitlines()

PEER_NAME = "someone"


@pytest.fixture(scope="module")
def embedder() -> Embedder:
    """The real embedding model."""
    return Embedder()


@pytest.fixture(scope="module")
def colbert() -> ColBERTReranker:
    """The real reranking model."""
    return ColBERTReranker()


@pytest.fixture(scope="module")
def filled(
    tmp_path_factory: pytest.TempPathFactory, embedder: Embedder, colbert: ColBERTReranker
) -> tuple[Path, str, list[str]]:
    """A data folder holding every note, its peer, and the IDs of the ten facts."""
    folder = tmp_path_factory.mktemp("real") / "data"

    async def _fill() -> tuple[str, list[str]]:
        """Write the facts spread out among the unrelated notes."""
        api = MemoryAPI(data_dir=str(folder), embedder=embedder)
        await api.initialize()
        try:
            peer = await api.create_peer(PEER_NAME)
            texts = list(UNRELATED)
            step = len(texts) // len(FACTS)
            for i, (fact, _) in enumerate(FACTS):
                texts.insert(i * (step + 1), fact)
            notes = [
                await api._sqlite.create_note(
                    peer.id, text, importance=compute_importance(0.5)
                )
                for text in texts
            ]
            vectors = embedder.embed_documents(texts)
            api._zvec.insert_batch([(n.id, v) for n, v in zip(notes, vectors)])
            assert await store_note_tokens(api._sqlite, colbert, notes)
            ids = {n.content: n.id for n in notes}
            return peer.id, [ids[fact] for fact, _ in FACTS]
        finally:
            await api.close()

    peer_id, fact_ids = asyncio.run(_fill())
    return folder, peer_id, fact_ids


@pytest.fixture
async def api(
    filled: tuple[Path, str, list[str]],
    tmp_path: Path,
    embedder: Embedder,
    colbert: ColBERTReranker,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[MemoryAPI]:
    """A MemoryAPI on its own copy of the folder, without random exploration."""
    monkeypatch.setattr("mnemosyne.api.memory_api.create_reranker", lambda: colbert)
    monkeypatch.setattr("mnemosyne.refinement.antisycophancy.random.random", lambda: 1.0)
    shutil.copytree(filled[0], tmp_path / "data")
    opened = MemoryAPI(data_dir=str(tmp_path / "data"), embedder=embedder)
    await opened.initialize()
    yield opened
    await opened.close()


async def _positions(api: MemoryAPI, peer_id: str, fact_ids: list[str]) -> list[int | None]:
    """Return where each fact ranks for its question, None when not in the top 10."""
    positions: list[int | None] = []
    for (_, question), fact_id in zip(FACTS, fact_ids):
        found = [r.note.id for r in await api.retrieve(question, peer_id, limit=10)]
        positions.append(found.index(fact_id) + 1 if fact_id in found else None)
    return positions


async def _set_surfaced(api: MemoryAPI, fact_ids: list[str], times: int) -> None:
    """Record that only the ten facts were shown this often."""
    for fact_id in fact_ids:
        await api._sqlite.update_note(fact_id, times_surfaced=times)


async def test_natural_questions_get_keyword_hits(api, filled):
    _, peer_id, fact_ids = filled
    missed = [
        question
        for (_, question), fact_id in zip(FACTS, fact_ids)
        if fact_id not in [n.id for n in await api.search_keyword(question, peer_id)]
    ]
    assert missed == []


async def test_fresh_answers_rank_first(api, filled):
    _, peer_id, fact_ids = filled
    assert await _positions(api, peer_id, fact_ids) == [1] * len(FACTS)


@pytest.mark.parametrize("times", [10, 200])
async def test_answers_stay_in_the_top_ten_with_use(api, filled, times):
    _, peer_id, fact_ids = filled
    await _set_surfaced(api, fact_ids, times)
    positions = await _positions(api, peer_id, fact_ids)
    assert None not in positions, f"positions after {times} surfacings: {positions}"


# Several notes answer this one about equally well, so ratings should decide. They
# do not move a clear answer: its lead is larger than the limit on the boost.
OPEN_QUESTION = "Which sports do I do?"


async def _rate(api: MemoryAPI, peer_id: str, place: int, kind: str, times: int) -> int:
    """Rate the result at a place and return its new place, 11 when it is gone."""
    results = await api.retrieve(OPEN_QUESTION, peer_id, limit=10)
    rated = results[place - 1].note.id
    for _ in range(times):
        await api.record_feedback(peer_id, None, [rated], kind, query=OPEN_QUESTION)
    after = [r.note.id for r in await api.retrieve(OPEN_QUESTION, peer_id, limit=10)]
    return after.index(rated) + 1 if rated in after else 11


async def test_thumbs_down_still_reorders(api, filled):
    assert await _rate(api, filled[1], place=1, kind="thumbs_down", times=2) > 1


async def test_thumbs_up_still_reorders(api, filled):
    assert await _rate(api, filled[1], place=4, kind="thumbs_up", times=1) < 4
