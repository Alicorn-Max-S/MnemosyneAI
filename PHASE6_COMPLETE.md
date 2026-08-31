# Phase 6 Complete — Refinement Layer

Mnemosyne's refinement layer closes the loop between what the system surfaces and
what the user actually found useful: learned Q-values, a reflective retrieval
loop for multi-hop questions, and five guards that stop memory-powered
personalization from turning into a mirror.

Version: **0.6.2**. Full suite: **534 tests passing**.

---

## New Files

| File | What it does |
|---|---|
| `mnemosyne/refinement/__init__.py` | Factories: `create_qvalue_tracker`, `create_feedback_processor`, `create_correction_handler`, `create_router`, `create_reflective_retriever`, `create_agent_topic_tracker` |
| `mnemosyne/refinement/qvalue.py` | MemRL Q-value tracking: temporal-difference updates, z-score normalization, clamped additive composite boost |
| `mnemosyne/refinement/feedback.py` | `FeedbackProcessor` — thumbs up/down, implicit signals, the memory correction flow, feedback history |
| `mnemosyne/refinement/correction.py` | `CorrectionHandler` — heuristic contradiction detection (signal words + cosine), no LLM call |
| `mnemosyne/refinement/router.py` | `RetrievalRouter` — four voting signals classify a query simple vs complex |
| `mnemosyne/refinement/reflective.py` | `ReflectiveRetriever` — the MemR3 retrieve/reflect/answer loop with evidence-gap tracking and mask-based de-duplication |
| `mnemosyne/refinement/antisycophancy.py` | Topic diversity cap, epsilon-greedy exploration, the anti-sycophancy prompt, `AgentTopicTracker` |
| `mnemosyne/utils/unionfind.py` | Shared `UnionFind` — clustering for both batch dedup and the topic diversity cap, no graph dependency |
| `tests/test_qvalue.py` | Q-value updates, normalization, boost clamping |
| `tests/test_feedback.py` | Explicit/implicit feedback, correction flow, event persistence |
| `tests/test_correction.py` | Correction detection heuristics |
| `tests/test_router.py` | Query classification signals |
| `tests/test_reflective.py` | Reflective loop, masking, early stopping, LLM failure fallback |
| `tests/test_antisycophancy.py` | All four guard layers in isolation (32 tests) |
| `tests/test_refinement_pipeline.py` | End-to-end: feedback → ranking, correction → retrieval, guard composition, reflective simple path (19 tests) |

## Modified Files

| File | Change |
|---|---|
| `mnemosyne/config.py` | Phase 6 constants: Q-value, feedback, correction, router, MemR3, and anti-sycophancy blocks |
| `mnemosyne/models.py` | `RetrievalResult` gained `q_value_boost` / `agent_topic_penalty`; added `ReflectiveResult` and `FeedbackEvent` |
| `mnemosyne/db/sqlite_store.py` | `feedback_events` + `agent_topic_tracker` tables; correction columns on `notes` with an ALTER-based migration; Q-value, feedback, `get_random_note`, and agent-topic CRUD |
| `mnemosyne/retrieval/scorer.py` | `compute_agent_topic_penalty`; composite score takes `q_boost` (additive) and `agent_topic_penalty` (multiplicative) |
| `mnemosyne/retrieval/retriever.py` | Excludes invalidated notes; applies Q-value boosts and the agent-topic penalty; runs the topic diversity cap and epsilon exploration; new `agent_topic_tracker` and `enable_antisycophancy` params |
| `mnemosyne/retrieval/__init__.py` | `create_retriever` passes the new params through |
| `mnemosyne/dreamer/dedup.py` | Uses the shared `UnionFind` instead of a private copy |
| `mnemosyne/api/memory_api.py` | Wires the refinement layer; adds `retrieve_reflective`, `record_feedback`, `get_feedback_history` |
| `tests/test_link_expansion.py` | Two tests opt out of the guards so exploration cannot inject a note they assert is absent |
| `CLAUDE.md` | Refinement directory, Phase 6 test command, suite count |
| `pyproject.toml` | Version 0.6.1 → 0.6.2 |

---

## Test Commands

```bash
# Phase 6 only
python3 -m pytest tests/test_qvalue.py tests/test_feedback.py \
  tests/test_correction.py tests/test_router.py tests/test_reflective.py \
  tests/test_antisycophancy.py tests/test_refinement_pipeline.py -v

# The anti-sycophancy guards and the integration suite
python3 -m pytest tests/test_antisycophancy.py tests/test_refinement_pipeline.py -v

# Everything
python3 -m pytest tests/ -v
```

---

## Usage

### Feedback → Q-values

```python
results = await api.retrieve("what did I say about the migration?", peer_id)
note_ids = [r.note.id for r in results]

# Explicit
await api.record_feedback(peer_id, session_id, note_ids, "thumbs_up")
await api.record_feedback(peer_id, session_id, note_ids, "thumbs_down")

# Implicit — engagement vs. an abrupt topic change
await api.record_feedback(peer_id, session_id, note_ids, "implicit_positive")
await api.record_feedback(peer_id, session_id, note_ids, "implicit_negative")

history = await api.get_feedback_history(peer_id, limit=20)
```

Rewards move Q with `Q_new = 0.9 * Q_old + 0.1 * reward`, asymmetric by design
(+1.0 up, -0.5 down). At retrieval the Q-value is z-scored against the peer's
last 100 notes, scaled by 0.15, clamped to ±0.3, and **added** to the composite
score — never multiplied, so one bad rating cannot zero out a relevant memory.

### Memory correction

```python
replacement = await api.record_feedback(
    peer_id, session_id,
    note_ids=[stale_note_id],
    feedback_type="correction",
    correction_text="Actually I moved to Munich last year",
)
# stale note: is_invalidated=1, confidence dropped to 0.3, Q penalized, never deleted
# replacement: provenance="user_confirmed", confidence=1.0, correction_of=stale_note_id
```

Conversational detection, when you want it inferred rather than declared:

```python
from mnemosyne.refinement import create_correction_handler

handler = create_correction_handler(db, embedder, zvec, feedback_processor)
candidate = await handler.detect_correction(user_message, surfaced_note_ids, peer_id)
if candidate is not None:
    replacement = await handler.apply_correction(candidate, peer_id, session_id)
```

Detection requires *both* a correction signal word ("no", "actually", "that's
wrong", …) and cosine > 0.6 against a surfaced note. Pure heuristic, no LLM call.

### Reflective retrieval

```python
outcome = await api.retrieve_reflective("how many projects did I ship before the move?", peer_id)
outcome.is_complex   # False → one standard retrieval, no LLM call
outcome.iterations   # 0 for simple, 1-3 for complex
outcome.evidence     # {note_id: confirmed fact}
outcome.gaps         # what the loop still could not answer
outcome.latency_ms
```

~88% of conversational queries route simple and never touch the network. The
reflect step needs `NOUSRESEARCH_API_KEY`; without it complex queries still
gather evidence but stop after the first pass.

### Anti-sycophancy

The guards are on by default inside `MemoryAPI`. To use them directly:

```python
from mnemosyne.refinement import (
    AgentTopicTracker, Topic,
    enforce_topic_diversity, apply_epsilon_exploration,
    generate_antisycophancy_prompt,
)

results = await enforce_topic_diversity(results, embedder)        # cap any topic at 40%
results = await apply_epsilon_exploration(results, peer_id, db)   # p=0.1 random memory

prompt = generate_antisycophancy_prompt(profile_text, len(results))

tracker = AgentTopicTracker(db)
await tracker.track_session(
    peer_id, session_id,
    organic_topics=[Topic(embedding=vec, note_ids=[...])],   # user raised these
    agent_topics=[Topic(embedding=vec, note_ids=[...])],     # the agent did
)
flagged = await tracker.get_flagged_notes(peer_id)  # scored at 0.5x
```

Retrieval applies them in this order:

```
ColBERT rerank → MMR dedup → topic diversity cap → truncate → epsilon exploration → record access
```

Turn them off for a deterministic pipeline:

```python
retriever = Retriever(db, zvec, embedder, enable_antisycophancy=False)
```

---

## Known Limitations

- **Exploration runs after truncation, not before.** The spec orders exploration
  ahead of the truncate step, but swapping the lowest of ~30 candidates when only
  10 are returned would be invisible to the caller. Exploration therefore
  operates on the final window so the injected note actually reaches the user.
  The layer order relative to the diversity cap is unchanged.
- **The diversity cap can only drop, never refill.** It has no access to
  candidates outside the list it is handed, so freed slots are filled by
  next-best results only insofar as truncation pulls them up. A set that
  collapses into one cluster is returned untouched rather than trimmed to one
  result.
- **`AgentTopicTracker` cannot name notes it was never given.** `track_session`
  accepts bare embedding vectors, but `get_flagged_notes` can only return note
  IDs supplied via `Topic(embedding=..., note_ids=[...])`. Fed bare vectors it
  flags topics correctly and returns an empty note list, so the 0.5× penalty
  never applies.
- **Nothing calls `track_session` automatically yet.** No pipeline stage
  classifies a session's topics as organic vs agent-introduced, so Layer 5 is
  wired end-to-end and tested but inert until a caller feeds it.
- **Topic clustering is O(n²)** in the result count. Fine at ~10-30 results
  (<5ms); it would need revisiting if the final limit grew by an order of
  magnitude.
- **Exploration makes retrieval nondeterministic** — roughly one query in ten
  returns a result the query did not earn, tagged `source="exploration"` with
  `score=0.0`. Tests that assert exact result sets must either mock
  `random.random` or pass `enable_antisycophancy=False`.
- **Q-value normalization needs a corpus.** Below 10 notes for a peer, raw
  Q-values are used unnormalized, so early feedback moves ranking less than it
  will once the memory fills out.
- **The reflect step is unverified against the live API.** Every test mocks the
  NousResearch call; the JSON contract has not been exercised against DeepSeek
  V3.2 in production.
