# Mnemosyne — AI Agent Memory System

## Overview
Mnemosyne is a next-generation AI agent memory system using SQLite + Zvec (embedded vector DB) + nomic-embed-text-v1.5. No external servers — everything runs in-process.

## Stack
Python 3.11. SQLite (aiosqlite) for structured data + FTS5. Zvec v0.9.0 (Alibaba) for vector search. sentence-transformers + ONNX Runtime for embeddings. Pydantic v2 for models. pytest + pytest-asyncio for tests.

## Target Deployment
Hostinger VPS: 4 vCPU, 16GB RAM, Ubuntu 24.04, Docker. CPU-only — no GPU.

## Key Directories
- `mnemosyne/` — main package
- `mnemosyne/db/` — SQLite store, schema, CRUD
- `mnemosyne/vectors/` — Zvec store + embedding model wrapper
- `mnemosyne/api/` — high-level MemoryAPI coordinating SQLite + Zvec
- `mnemosyne/models.py` — Pydantic data models
- `mnemosyne/llm/` — LLM provider presets (Inworld, Tinker, NousResearch), chosen with `MNEMOSYNE_LLM_PROVIDER`, plus the per-job models and keys behind the web app's Settings tab; see SPEC.md "Environment Variables"
- `mnemosyne/config.py` — all constants and configuration
- `mnemosyne/intelligence/` — ColBERT reranker, A-MEM linker
- `mnemosyne/forget.py` — erases what the user said from every place that holds it. A new column or file with user text has to be added there; `tests/test_forget.py` fails until it is
- `mnemosyne/behavior/` — what the agent did and how the user reacted. In the Dreamer cycle a model reviews finished conversations (`reviewer.py`, `validate.py`), a second call checks what it noted (`recheck.py`), another call finds what the reactions have in common (`distiller.py`), and `scoring.py` chooses up to ten core guidelines without a model, beside those the user confirmed. `context.py` builds the two text blocks of `MemoryAPI.get_context()`, which is what an agent gets
- `mnemosyne/dreamer/` — the background cycle: dedup, relations, links, statements and their checks, then behavioral memory
- `mnemosyne/retrieval/` — notes and raw messages: search, scoring, the Peer Card, and how a memory is written for a model (`render.py`)
- `mnemosyne/pipeline/` — from a message to notes: worker, Extractor, NoteWriter
- `mnemosyne/web/` — the web app: `app.py`, `index.html`, and `dreams.py`, which runs the cycles
- `mnemosyne/importer/` — `python3 -m mnemosyne.importer`, writes chat history through SQLiteStore only, never Zvec
- `mnemosyne/refinement/` — MemRL Q-values, user feedback, memory correction, adaptive routing, MemR3 reflective loop, anti-sycophancy guards
- `tests/` — pytest test suite

## Commands
- Use `python3` (not `python`) to run all commands.
- Install: `python3 -m pip install -e ".[dev]"`
- Test: `python3 -m pytest tests/ -v` — about 1,900 tests (those that load the real models need Hugging Face access)
- Test single file: `python3 -m pytest tests/test_sqlite_store.py -v`
- Phase 4 tests: `python3 -m pytest tests/test_reranker.py tests/test_linker.py tests/test_link_expansion.py tests/test_intelligence_pipeline.py -v`
- Behavioral memory tests: `python3 -m pytest tests/test_behavior_*.py -v`
- Phase 6 tests: `python3 -m pytest tests/test_qvalue.py tests/test_feedback.py tests/test_correction.py tests/test_router.py tests/test_reflective.py tests/test_antisycophancy.py tests/test_refinement_pipeline.py -v`

## Code Standards
- Type hints on every function signature and return type. Use `str | None` not `Optional[str]`.
- Docstrings on every public method.
- Async all SQLite operations via aiosqlite. Zvec is sync — wrap with `asyncio.to_thread()`.
- Parameterized SQL queries only. Never f-strings for SQL.
- All IDs are ULIDs (26-char, time-sortable strings). Use `python-ulid`: `from ulid import ULID; str(ULID())`.
- Log with `logging.getLogger(__name__)`. INFO for operations, DEBUG for details, WARNING for fallbacks.

## Critical Library Notes

### nomic-embed-text-v1.5

The model repo on HuggingFace already contains pre-exported ONNX weights in its `onnx/` directory. sentence-transformers can load these directly with `backend="onnx"` for ~3x CPU speedup. Use ONNX as the primary backend, with PyTorch as fallback.

```python
from sentence_transformers import SentenceTransformer

# Primary: ONNX backend (~3x faster on CPU)
try:
    model = SentenceTransformer(
        "nomic-ai/nomic-embed-text-v1.5",
        trust_remote_code=True,
        truncate_dim=384,
        backend="onnx",
    )
except Exception:
    # Fallback: PyTorch backend
    model = SentenceTransformer(
        "nomic-ai/nomic-embed-text-v1.5",
        trust_remote_code=True,
        truncate_dim=384,
    )
```
- `trust_remote_code=True` is REQUIRED for both backends. Without it the model fails to load.
- `truncate_dim=384` activates Matryoshka truncation (768 → 384 dims).
- REQUIRES task prefixes: prepend `"search_document: "` for documents, `"search_query: "` for queries.
- ONNX backend requires `onnxruntime` package. If it's not installed, fall back to PyTorch.
- Model is ~500MB, downloads on first use. The ONNX variant may download additional files.

### Zvec (v0.9.0)
```python
import zvec
schema = zvec.CollectionSchema(
    name="mnemosyne_notes",
    vectors=zvec.VectorSchema("embedding", zvec.DataType.VECTOR_FP32, 384),
)
collection = zvec.create_and_open(path="./data/zvec_notes", schema=schema)
collection.insert([zvec.Doc(id="note_abc", vectors={"embedding": [0.1, ...]})])
collection.optimize()  # builds the HNSW index. Never after every insert, see below
results = collection.query(zvec.VectorQuery("embedding", vector=[0.1, ...]), topk=20)
collection.delete(ids="note_abc")
```
- Synchronous API — use `asyncio.to_thread()` from async code.
- Do NOT use scalar FieldSchema fields — the API is too new and may be flaky. Filter by peer_id on the SQLite side.
- A search finds new vectors without `optimize()`. `ZvecStore` calls it once per 1,000 vectors: every call leaves a small file that stays open for good, so calling it after each insert ran the server out of file handles.
- Go through `ZvecStore` only. It lets one call run at a time over all collections; without that Zvec 0.9.0 locks up for good, even when nothing is written (see SPEC.md, "zvec_store.py").

### python-ulid
```python
from ulid import ULID
new_id = str(ULID())  # e.g. "01HASFKBN8SKZTSVVS03K5AMMS"
```

### pylate (ColBERT)
- Model: answerdotai/answerai-colbert-small-v1 (~130MB, 33M params)
- Load once: `pylate.models.ColBERT(model_name_or_path=...)`, in `intelligence/reranker.py`
- Token embeddings of notes are stored in SQLite when a note is written. A search encodes only the question
- Graceful fallback if model fails to load

### aiosqlite
```python
async with aiosqlite.connect(path) as db:
    db.row_factory = aiosqlite.Row  # dict-like access
    await db.execute("PRAGMA journal_mode = WAL")
```

## Known Gotchas
- FTS5 virtual tables with `content=` (external content) REQUIRE manual sync triggers (AFTER INSERT, AFTER DELETE, AFTER UPDATE on the source table). Without these triggers, FTS5 search will not find any data.
- Zvec keeps a file open for every `optimize()` that followed an insert. See "Zvec" above before you call it.
- nomic-embed produces different embeddings for the same text with different prefixes. Document and query prefixes are NOT interchangeable.
- The ONNX backend failing to load is handled by fallback — it is not an error. Log it at WARNING and continue with PyTorch. Both backends produce identical embeddings.

## Verification
After any code change:
1. `pytest tests/ -v` — all tests pass
2. Manually verify: add a note → keyword search finds it → vector search finds it → hybrid search finds it
