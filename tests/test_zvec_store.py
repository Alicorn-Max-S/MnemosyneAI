"""Tests for the ZvecStore vector store."""

import glob
import os
import random
import subprocess
import sys

import pytest
from ulid import ULID

from mnemosyne.config import EMBEDDING_DIM
from mnemosyne.vectors import zvec_store
from mnemosyne.vectors.zvec_store import ZvecStore


def _random_embedding(dim: int = 384) -> list[float]:
    """Generate a random embedding vector."""
    return [random.gauss(0, 1) for _ in range(dim)]


@pytest.fixture
def store(tmp_path: str) -> ZvecStore:
    """Create a ZvecStore in a temp directory."""
    return ZvecStore(data_dir=str(tmp_path))


def test_insert_and_query(store: ZvecStore) -> None:
    """Insert one doc and query with the same embedding to find it."""
    emb = _random_embedding()
    store.insert("note_001", emb)

    results = store.search(emb, top_k=5)
    assert len(results) >= 1
    assert results[0]["id"] == "note_001"
    assert isinstance(results[0]["score"], float)


def test_batch_insert_and_search(store: ZvecStore) -> None:
    """Batch insert multiple docs and verify ranked results."""
    target = _random_embedding()
    # Insert the target and some noise
    items = [("target", target)]
    for i in range(5):
        items.append((f"noise_{i}", _random_embedding()))
    store.insert_batch(items)

    results = store.search(target, top_k=10)
    assert len(results) >= 1
    # The target should be the top result (closest to itself)
    assert results[0]["id"] == "target"


def test_delete_removes_from_results(store: ZvecStore) -> None:
    """After deleting a doc, it should not appear in search results."""
    emb = _random_embedding()
    store.insert("to_delete", emb)

    # Confirm it's found
    results = store.search(emb, top_k=5)
    found_ids = [r["id"] for r in results]
    assert "to_delete" in found_ids

    # Delete and re-query
    store.delete("to_delete")
    store.optimize()
    results = store.search(emb, top_k=5)
    found_ids = [r["id"] for r in results]
    assert "to_delete" not in found_ids


def test_empty_query(store: ZvecStore) -> None:
    """Querying an empty collection should return an empty list."""
    results = store.search(_random_embedding(), top_k=5)
    assert results == []


def test_stats(store: ZvecStore) -> None:
    """stats() should return a dict with path info."""
    info = store.stats()
    assert "path" in info


def files_of(store: ZvecStore) -> int:
    """Count the files that Zvec keeps open for good."""
    return len(glob.glob(os.path.join(store._path, "**", "*.sst"), recursive=True))


def test_single_writes_leave_no_file_each(tmp_path, monkeypatch):
    """About 500 of them used to exhaust the process's file handles."""
    monkeypatch.setattr(zvec_store, "ZVEC_OPTIMIZE_EVERY", 50)
    store = ZvecStore(str(tmp_path))
    vectors = {str(ULID()): _random_embedding() for _ in range(120)}
    for key, vector in vectors.items():
        store.insert(key, vector)
        assert store.search(vector, top_k=1)[0]["id"] == key  # before it is in the index
    assert files_of(store) <= 2
    store.close()

    again = ZvecStore(str(tmp_path))
    assert files_of(again) <= 3
    assert all(again.search(v, top_k=1)[0]["id"] == k for k, v in vectors.items())


def test_a_folder_with_too_many_files_is_written_anew(tmp_path, monkeypatch):
    """As older versions left it, one file for every write."""
    monkeypatch.setattr(zvec_store, "ZVEC_OPTIMIZE_EVERY", 1)
    store = ZvecStore(str(tmp_path))
    vectors = {str(ULID()): _random_embedding() for _ in range(30)}
    for key, vector in vectors.items():
        store.insert(key, vector)
    assert files_of(store) >= 30
    store.close()

    monkeypatch.setattr(zvec_store, "ZVEC_MAX_FILES", 20)
    again = ZvecStore(str(tmp_path))
    assert files_of(again) <= 2
    assert set(again.fetch(list(vectors))) == set(vectors)
    assert all(again.search(v, top_k=1)[0]["id"] == k for k, v in vectors.items())


def test_a_killed_process_loses_no_vector(tmp_path):
    """Nothing of it was in the index yet."""
    script = (
        "import os, signal, sys\n"
        "from mnemosyne.vectors.zvec_store import ZvecStore\n"
        "store = ZvecStore(sys.argv[1])\n"
        "for i in range(40): store.insert(f'n{i:02}', [float(i == j) for j in range(384)])\n"
        "os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], timeout=60)
    assert len(ZvecStore(str(tmp_path)).fetch([f"n{i:02}" for i in range(40)])) == 40


def test_two_collections_searched_at_once_do_not_lock_up(tmp_path):
    """Each search keeps one of Zvec's threads waiting for another, and here it has two."""
    code = """
import sys, threading, time
import numpy as np
from mnemosyne.vectors.zvec_store import ZvecStore
rows = np.random.default_rng(0).normal(size=(1300, 384)).tolist()
stores = [ZvecStore(sys.argv[1], name, name) for name in ("notes", "messages")]
for store in stores:
    store.insert_batch([(f"n{i}", rows[i]) for i in range(900)])
    store.optimize()
    store.insert_batch([(f"n{i}", rows[i]) for i in range(900, 1300)])  # a second segment
    for i in range(0, 1300, 9):
        store.delete(f"n{i}")
end, done = time.monotonic() + 3, []
def search(store):
    while time.monotonic() < end:
        assert len(store.search(rows[1], 20)) == 20
    done.append("search")
threads = [threading.Thread(target=search, args=(s,)) for s in stores * 2]
[t.start() for t in threads]
[t.join() for t in threads]
print(len(done))
"""
    done = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code, str(tmp_path)],
        capture_output=True, text=True, timeout=20, env={**os.environ, "OMP_NUM_THREADS": "1"},
    )
    assert done.stdout.strip().endswith("4"), done.stderr[-2000:]


def test_fetch_returns_stored_vectors(tmp_path):
    store = ZvecStore(str(tmp_path))
    vectors = {f"n{i}": [float(i == j) for j in range(EMBEDDING_DIM)] for i in range(3)}
    store.insert_batch(list(vectors.items()))
    assert store.fetch(["n0", "n2", "missing"]) == {"n0": vectors["n0"], "n2": vectors["n2"]}
    assert store.fetch([]) == {}


def test_a_refused_vector_is_an_error(store, monkeypatch):
    """Zvec reports it in a status and raises nothing."""
    import zvec

    class _Refuses:
        def upsert(self, docs):
            return [zvec.Status.InternalError("no") for _ in docs]

    monkeypatch.setattr(store, "_collection", _Refuses())
    with pytest.raises(RuntimeError, match="refused"):
        store.insert("a", [0.1] * 384)


def test_storing_again_replaces(store):
    store.insert("a", [1.0] + [0.0] * 383)
    store.insert("a", [0.0, 1.0] + [0.0] * 382)
    assert store.fetch(["a"])["a"][:2] == [0.0, 1.0]
    assert len(store.search([0.0, 1.0] + [0.0] * 382, 5)) == 1


def test_more_vectors_than_one_write_takes(store):
    store.insert_batch([(str(i), [1.0] + [0.0] * 383) for i in range(1500)])
    assert len(store.fetch(["0", "1499"])) == 2


def test_searches_during_writes_do_not_lock_up(tmp_path):
    """Run in a process of its own, because Zvec's lock-up could not be ended otherwise."""
    code = """
import sys, threading, time
import numpy as np
from mnemosyne.vectors.zvec_store import ZvecStore
store = ZvecStore(sys.argv[1])
rows = np.random.default_rng(0).normal(size=(500, 384)).tolist()
store.insert_batch([(f"n{i}", row) for i, row in enumerate(rows)])
end, done = time.monotonic() + 3, []
waits = []
def search():
    while time.monotonic() < end:
        began = time.monotonic()
        assert len(store.search(rows[0], 20)) == 20
        waits.append(time.monotonic() - began)
    done.append("search")
def write():
    n = 0
    while time.monotonic() < end:
        n += 1
        store.insert_batch([(f"w{n}", rows[n % 500])])
        store.delete(f"w{n}")
    done.append("write")
threads = [threading.Thread(target=t) for t in (search, search, search, search, write)]
[t.start() for t in threads]
[t.join() for t in threads]
store.close()
# A writer that never pauses must not keep the searches waiting either.
assert len(waits) > 50 and max(waits) < 1.5, (len(waits), max(waits))
print(sorted(done))
"""
    done = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code, str(tmp_path)],
        capture_output=True, text=True, timeout=20,
        env={**os.environ, "OMP_NUM_THREADS": "1"},  # the store makes it two
    )
    assert "['search', 'search', 'search', 'search', 'write']" in done.stdout, done.stderr[-2000:]
