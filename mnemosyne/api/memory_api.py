"""High-level MemoryAPI coordinating SQLite + Zvec."""

import asyncio
import logging
import os
from collections.abc import Callable, Collection
from contextlib import AbstractAsyncContextManager
from functools import partial

from mnemosyne.behavior.context import ContextBuilder
from mnemosyne.behavior.store import BehaviorStore
from mnemosyne.config import (
    BACKFILL_PRIORITY,
    BEHAVIOR_SEARCH_LIMIT,
    DEFAULT_DATA_DIR,
    DERIVE_MAX_ATTEMPTS,
    DREAMER_REQUEST_TIMEOUT,
    FEEDBACK_HISTORY_LIMIT,
    FEEDBACK_SIGNAL_NEGATIVE,
    FEEDBACK_SIGNAL_POSITIVE,
    FEEDBACK_TYPE_CORRECTION,
    FEEDBACK_TYPE_IMPLICIT_NEGATIVE,
    FEEDBACK_TYPE_IMPLICIT_POSITIVE,
    FEEDBACK_TYPE_THUMBS_DOWN,
    FEEDBACK_TYPE_THUMBS_UP,
    INDEX_NOTES_BATCH,
    LLM_JOB_DREAM,
    LLM_JOB_EXTRACT,
    LLM_JOB_REFLECT,
    LLM_JOB_SCORE,
    LLM_REQUEST_TIMEOUT,
    RAW_MESSAGE_RESULTS,
    RRF_K,
    SQLITE_DB_NAME,
    TASK_DERIVE,
    TASK_DERIVE_VERBATIM,
    TASK_INDEX_MESSAGE,
    TASK_INDEX_NOTES,
    TASK_RETRY_DELAYS,
    TRUST_EXTERNAL,
    TRUST_USER,
    ZVEC_MESSAGES_DIR,
    ZVEC_MESSAGES_NAME,
)
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.dreamer import (
    ChatBatchClient,
    CycleResult,
    GeminiClient,
    create_dreamer,
    create_dreamer_backend,
)
from mnemosyne.forget import Forgetter
from mnemosyne.graph import MAGMAGraph, create_magma_graph
from mnemosyne.intelligence import create_linker, create_reranker
from mnemosyne.llm import LLMProvider, LLMSettings, provider_from_env
from mnemosyne.llm.gate import RequestGate
from mnemosyne.llm.usage import count_tokens
from mnemosyne.models import (
    BehavioralNote,
    BehavioralResult,
    FeedbackEvent,
    ForgetPreview,
    ForgetReport,
    Guideline,
    MemoryContext,
    Message,
    MessageResult,
    NewNote,
    Note,
    Peer,
    PeerCard,
    ReflectiveResult,
    RetrievalResult,
    Session,
    TaskItem,
)
from mnemosyne.pipeline.deriver import Deriver, SplitDeriver, VerbatimDeriver
from mnemosyne.pipeline.handlers import handle_derive, handle_index_notes
from mnemosyne.pipeline.intake import ingest_message
from mnemosyne.pipeline.message_index import handle_index_message
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.pipeline.worker import HandlerFn, Pause, Worker
from mnemosyne.refinement import (
    create_agent_topic_tracker,
    create_feedback_processor,
    create_qvalue_tracker,
    create_reflective_retriever,
    create_router,
)
from mnemosyne.retrieval import create_retriever
from mnemosyne.retrieval.evidence import add_evidence
from mnemosyne.retrieval.keywords import build_fts_query
from mnemosyne.retrieval.messages import MessageSearch
from mnemosyne.retrieval.peer_card import build_peer_card
from mnemosyne.retrieval.render import add_sources, unscored
from mnemosyne.retrieval.scorer import compute_importance
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.vectors.notes import search_live_notes, when_vector_id
from mnemosyne.vectors.zvec_store import ZvecStore

logger = logging.getLogger(__name__)


class MemoryAPI:
    """Public coordination layer tying SQLite, Zvec, and Embedder together."""

    def __init__(
        self,
        data_dir: str = DEFAULT_DATA_DIR,
        embedder: Embedder | None = None,
        llm_provider: str | None = None,
        llm_model: str | None = None,
        llm_settings: LLMSettings | None = None,
    ) -> None:
        """Store configuration; call initialize() before use.

        `llm_provider` is "inworld", "tinker", or "nousresearch", and
        `llm_model` a model ID on that provider. They default to the
        MNEMOSYNE_LLM_PROVIDER and MNEMOSYNE_LLM_MODEL environment variables.

        `llm_settings` replaces all of these with a key per provider and a model
        per job, which configure_llms() can change later.
        """
        self.data_dir = data_dir
        self._llm_provider = llm_provider
        self._llm_model = llm_model
        self._llm_settings = llm_settings
        self._llm_clients: list[Deriver | ChatBatchClient] = []
        self._workers: list[Worker] = []
        self._gates: dict[str, RequestGate] = {}  # by provider, for all its clients
        self._llm_slots = 1
        self._sqlite: SQLiteStore | None = None
        self._zvec: ZvecStore | None = None
        self._zvec_messages: ZvecStore | None = None
        self._writer: NoteWriter | None = None
        self._forgetter: Forgetter | None = None
        self._behavior: BehaviorStore | None = None
        self._context: ContextBuilder | None = None
        self._message_search: MessageSearch | None = None
        self._embedder: Embedder | None = embedder
        self._retriever = None
        self._colbert_reranker = None
        self._magma_graph: MAGMAGraph | None = None
        self._dreamer = None
        self._dreamer_backend = None
        self._qvalue_tracker = None
        self._feedback = None
        self._agent_topics = None
        self._deriver: Deriver | SplitDeriver | None = None
        self._router = None
        self._reflective = None

    async def initialize(self) -> None:
        """Create stores, load embedder if not injected, and prepare for use.

        Raises:
            LLMConfigError: If the configured LLM or Dreamer provider is unknown.
        """
        llm_provider = provider_from_env(self._llm_provider, self._llm_model)

        os.makedirs(self.data_dir, exist_ok=True)

        self._sqlite = SQLiteStore(os.path.join(self.data_dir, SQLITE_DB_NAME))
        await self._sqlite.initialize()

        if self._embedder is None:
            self._embedder = await asyncio.to_thread(Embedder)

        self._zvec = await asyncio.to_thread(ZvecStore, self.data_dir)
        self._zvec_messages = await asyncio.to_thread(
            ZvecStore, self.data_dir, ZVEC_MESSAGES_DIR, ZVEC_MESSAGES_NAME
        )
        self._message_search = MessageSearch(
            self._sqlite, self._embedder, self._zvec_messages
        )
        # Zvec allows one process per folder, so no other worker is running.
        await self._recover()

        # ColBERT reranker (lazy model load on first use)
        self._colbert_reranker = create_reranker()

        # MAGMA entity graph
        self._magma_graph = create_magma_graph(self._sqlite)

        # Everything that stores a note shares this writer, and with it one lock
        self._writer = NoteWriter(
            self._sqlite, self._embedder, self._zvec,
            linker=create_linker(self._sqlite, self._zvec, self._embedder),
            colbert_reranker=self._colbert_reranker,
            magma_graph=self._magma_graph,
        )

        self._forgetter = Forgetter(
            self._sqlite, self._zvec, self._zvec_messages, self._writer, self.data_dir
        )
        await self._forgetter.finish()

        # Refinement layer — MemRL Q-values and feedback ingestion
        self._qvalue_tracker = create_qvalue_tracker(self._sqlite)
        self._feedback = create_feedback_processor(
            self._sqlite, self._qvalue_tracker, self._writer
        )

        # Anti-sycophancy — tracks agent-introduced topics the user never took up
        self._agent_topics = create_agent_topic_tracker(self._sqlite)

        # Retriever with ColBERT reranker, Q-value boosting, and the
        # anti-sycophancy guards (topic diversity cap + epsilon exploration)
        self._retriever = create_retriever(
            self._sqlite, self._zvec, self._embedder,
            colbert_reranker=self._colbert_reranker,
            qvalue_tracker=self._qvalue_tracker,
            agent_topic_tracker=self._agent_topics,
        )

        self._behavior = BehaviorStore(self._sqlite)
        self._context = ContextBuilder(
            self._sqlite, self._embedder, self._retriever, self._message_search, self._behavior
        )

        # Adaptive routing; the MemR3 loop behind it needs an LLM client
        self._router = create_router(self._embedder, self._zvec)

        # LLM clients (optional). Without a key complex queries still route, but
        # cannot reflect, and there is no fact extraction and no Dreamer.
        if self._llm_settings is not None:
            self.configure_llms(self._llm_settings)
        elif llm_provider.api_key():
            client = Deriver.from_provider(
                llm_provider, slot=self._gate(llm_provider).message
            )
            # One model does both, and also looks again at what code refused.
            self._deriver = SplitDeriver(client, client)
            self._llm_slots = llm_provider.max_concurrency
            # Someone waits for this one's answers, so it does not queue behind messages.
            reflect_client = Deriver.from_provider(llm_provider)
            self._llm_clients += [client, reflect_client]
            logger.info(
                "LLM client uses %s (%s)", llm_provider.name, llm_provider.model
            )
            self._connect(reflect_client, create_dreamer_backend(
                llm_provider, lambda provider: self._gate(provider).background
            ))
        else:
            logger.warning(
                "%s is not set, so %s cannot be used for reflective retrieval",
                llm_provider.api_key_env, llm_provider.name,
            )
            self._connect(None, create_dreamer_backend(
                llm_provider, lambda provider: self._gate(provider).background
            ))

        logger.info("MemoryAPI initialized at %s", self.data_dir)

    async def _recover(self) -> None:
        """Take up what was left undone: claimed tasks, and whatever has no index.

        A crash leaves both. So does an older version, run on this data for a
        while, or a message stored through SQLiteStore alone.
        """
        await self._sqlite.recover_tasks()
        for message_id in await self._sqlite.get_unindexed_message_ids():
            await self._sqlite.enqueue_task(
                TASK_INDEX_MESSAGE,
                payload={"message_id": message_id},
                priority=BACKFILL_PRIORITY,
                max_attempts=DERIVE_MAX_ATTEMPTS,
            )
        note_ids = await self._sqlite.get_unindexed_note_ids()
        for i in range(0, len(note_ids), INDEX_NOTES_BATCH):
            await self._sqlite.enqueue_task(
                TASK_INDEX_NOTES,
                payload={"note_ids": note_ids[i:i + INDEX_NOTES_BATCH]},
                priority=BACKFILL_PRIORITY,
                max_attempts=DERIVE_MAX_ATTEMPTS,
            )

    def _gate(self, provider: LLMProvider) -> RequestGate:
        """Return the gate that everything using a provider shares."""
        return self._gates.setdefault(provider.name, RequestGate(provider.max_concurrency))

    def configure_llms(self, settings: LLMSettings) -> None:
        """Switch to other API keys or models, also for workers already running.

        Work in progress finishes on the client it started with. Messages that
        wait because a provider refused the old key are tried again at once.
        """
        self._llm_settings = settings

        def _client(
            job: str, kind: Callable[..., AbstractAsyncContextManager] | None = RequestGate.message,
            timeout: float = LLM_REQUEST_TIMEOUT,
        ) -> Deriver | None:
            """Create the client for one job, or None if no provider has a key."""
            resolved = settings.resolve(job)
            if resolved is None:
                return None
            provider, key = resolved
            logger.info("LLM job %s uses %s (%s)", job, provider.name, provider.model)
            client = Deriver.from_provider(
                provider, api_key=key, timeout=timeout,
                slot=kind and partial(kind, self._gate(provider)),
            )
            self._llm_clients.append(client)
            return client

        extractor, scorer = _client(LLM_JOB_EXTRACT), _client(LLM_JOB_SCORE)
        self._deriver = SplitDeriver(extractor, scorer) if extractor and scorer else None
        if self._deriver is not None:
            self._llm_slots = min(
                settings.resolve(job)[0].max_concurrency
                for job in (LLM_JOB_EXTRACT, LLM_JOB_SCORE)
            )
        dream = _client(LLM_JOB_DREAM, RequestGate.background, DREAMER_REQUEST_TIMEOUT)
        # The scoring model on a background slot: a second look at what the Dreamer left out.
        small = _client(LLM_JOB_SCORE, RequestGate.background, DREAMER_REQUEST_TIMEOUT)
        self._connect(
            # Someone waits for this answer, so it does not queue behind messages.
            _client(LLM_JOB_REFLECT, None),
            dream and ChatBatchClient(
                dream, max_concurrency=settings.resolve(LLM_JOB_DREAM)[0].max_concurrency
            ),
            small and ChatBatchClient(
                small, max_concurrency=settings.resolve(LLM_JOB_SCORE)[0].max_concurrency,
                job="limits",
            ),
        )
        for worker in self._workers:
            worker.update(self._task_handlers(), self._llm_slots)

    def _connect(
        self,
        reflect_client: Deriver | None,
        dreamer_backend: GeminiClient | ChatBatchClient | None,
        small_client: ChatBatchClient | None = None,
    ) -> None:
        """Build the parts that hold an LLM client: the MemR3 loop and the Dreamer."""
        self._reflective = create_reflective_retriever(
            self._retriever,
            router=self._router,
            deriver_client=reflect_client,
            embedder=self._embedder,
            message_search=self._message_search,
        )
        self._dreamer_backend = dreamer_backend
        self._dreamer = None
        if small_client is not None:
            self._llm_clients.append(small_client)
        if dreamer_backend is not None:
            if isinstance(dreamer_backend, ChatBatchClient):
                self._llm_clients.append(dreamer_backend)
            self._dreamer = create_dreamer(
                self._sqlite, self._embedder, self._zvec,
                dreamer_backend, deriver=None,
                note_writer=self._writer, small_client=small_client,
            )

    async def close(self) -> None:
        """Close both stores and the LLM clients, and release references."""
        if self._sqlite:
            await self._sqlite.close()
        for client in self._llm_clients:
            await client.close()
        for vectors in (self._zvec, self._zvec_messages):
            if vectors is not None:
                await asyncio.to_thread(vectors.close)
        self._llm_clients = []
        self._workers = []
        self._deriver = None
        self._dreamer_backend = None
        self._router = None
        self._reflective = None
        self._sqlite = None
        self._zvec = None
        self._zvec_messages = None
        self._writer = None
        self._forgetter = None
        self._behavior = None
        self._context = None
        self._message_search = None
        self._embedder = None
        self._retriever = None
        self._colbert_reranker = None
        self._magma_graph = None
        self._dreamer = None
        self._qvalue_tracker = None
        self._feedback = None
        self._agent_topics = None

    # ── Delegated CRUD ─────────────────────────────────────────────

    async def create_peer(
        self, name: str, peer_type: str = "user"
    ) -> Peer:
        """Create a new peer."""
        return await self._sqlite.create_peer(name, peer_type=peer_type)

    async def get_peer(self, peer_id: str) -> Peer | None:
        """Get a peer by ID."""
        return await self._sqlite.get_peer(peer_id)

    async def start_session(
        self, peer_id: str, created_at: str | None = None
    ) -> Session:
        """Start a new conversation session, which began at `created_at` or now."""
        return await self._sqlite.create_session(peer_id, created_at=created_at)

    async def get_session(self, session_id: str) -> Session | None:
        """Get a conversation by ID."""
        return await self._sqlite.get_session(session_id)

    async def end_session(self, session_id: str) -> Session | None:
        """End a session."""
        return await self._sqlite.end_session(session_id)

    async def add_message(
        self,
        session_id: str,
        peer_id: str,
        role: str,
        content: str,
        created_at: str | None = None,
        trust: str | None = None,
    ) -> Message:
        """Store a message without making notes of it.

        This is how an agent records its own replies. A user message becomes
        searchable. `trust` is by default the user for role "user", else an agent.
        """
        message_id = await ingest_message(
            session_id, peer_id, role, content, self._sqlite,
            derive=False, created_at=created_at, trust=trust,
        )
        return await self._sqlite.get_message(message_id)

    async def get_note(self, note_id: str) -> Note | None:
        """Get a note by ID."""
        return await self._sqlite.get_note(note_id)

    async def list_peers(self) -> list[Peer]:
        """List every known peer."""
        return await self._sqlite.list_peers()

    async def list_notes(self, peer_id: str, limit: int | None = None) -> list[Note]:
        """List a peer's notes, newest first, including invalidated ones."""
        return await self._sqlite.list_notes(peer_id, limit=limit)

    # ── Write pipeline ─────────────────────────────────────────────

    @property
    def can_extract(self) -> bool:
        """Whether LLM fact extraction is available (the LLM provider's key is set)."""
        return self._deriver is not None

    @property
    def extraction_pause(self) -> Pause | None:
        """Why messages wait to be extracted, or None while a provider answers."""
        return next((w.pause for w in self._workers if w.pause is not None), None)

    async def count_waiting_messages(self) -> int:
        """Count the messages that still have to be turned into notes."""
        return await self._sqlite.count_pending_tasks(TASK_DERIVE)

    async def submit_message(
        self,
        session_id: str,
        peer_id: str,
        content: str,
        verbatim: bool = False,
        created_at: str | None = None,
        timezone: str | None = None,
        trust: str = TRUST_USER,
    ) -> str:
        """Store a user message and queue it for the worker; returns its message ID.

        With `verbatim` the message becomes one note as written. Otherwise the
        LLM picks the quotes worth keeping. `created_at` is when it was said, by default
        now, and `timezone` the sender's, such as "Europe/Oslo". Text whose `trust`
        is "external" can be found by search_messages() but makes no notes.

        Raises:
            RuntimeError: If extraction is requested without an API key.
        """
        if not verbatim and trust != TRUST_EXTERNAL and not self.can_extract:
            raise RuntimeError("Extraction not available (no API key for the LLM provider)")
        return await ingest_message(
            session_id, peer_id, "user", content, self._sqlite,
            verbatim=verbatim, created_at=created_at, timezone=timezone, trust=trust,
        )

    async def get_message_outcome(
        self, message_id: str
    ) -> tuple[TaskItem | None, list[Note]]:
        """Return a submitted message's task and the notes made from it."""
        return await self._sqlite.get_message_outcome(message_id)

    def create_worker(self) -> Worker:
        """Create the background worker that turns submitted messages into notes."""
        worker = Worker(
            self._sqlite, self._task_handlers(),
            retry_delays=TASK_RETRY_DELAYS, llm_slots=self._llm_slots,
        )
        self._workers.append(worker)
        return worker

    def _task_handlers(self) -> dict[str, HandlerFn]:
        """Return a handler per task type that can run with the current LLM clients.

        They are tried in this order, so new notes come before indexing.
        """
        def _derive(deriver: Deriver | SplitDeriver | VerbatimDeriver) -> HandlerFn:
            async def _handle(task: TaskItem) -> None:
                with count_tokens() as used:
                    try:
                        await handle_derive(task, self._sqlite, deriver, self._writer)
                    finally:  # a task that fails was paid for as well
                        logger.info("Tokens of task %s: %s", task.id, used)
            return _handle

        async def _index_message(task: TaskItem) -> None:
            await handle_index_message(
                task, self._sqlite, self._embedder, self._zvec_messages
            )

        async def _index_notes(task: TaskItem) -> None:
            await handle_index_notes(task, self._sqlite, self._writer)

        handlers = {TASK_DERIVE_VERBATIM: _derive(VerbatimDeriver())}
        if self._deriver is not None:
            handlers[TASK_DERIVE] = _derive(self._deriver)
        handlers[TASK_INDEX_MESSAGE] = _index_message
        handlers[TASK_INDEX_NOTES] = _index_notes
        return handlers

    # ── Core coordination ──────────────────────────────────────────

    async def add_note(
        self,
        peer_id: str,
        content: str,
        session_id: str | None = None,
        note_type: str = "observation",
        provenance: str = "organic",
        durability: str = "contextual",
        emotional_weight: float = 0.5,
        keywords: list[str] | None = None,
        tags: list[str] | None = None,
        context_description: str | None = None,
        created_at: str | None = None,
        trust: str = TRUST_USER,
    ) -> Note:
        """Store a note as given, index it for every kind of search, and return it.

        `created_at` is when it was said, by default now, and `trust` who wrote it.

        Raises:
            ValueError: If the text is external, which never becomes a note.
        """
        note, = await self._writer.save(peer_id, [NewNote(
            content=content,
            context_description=context_description,
            keywords=keywords or [],
            tags=tags or [],
            note_type=note_type,
            provenance=provenance,
            trust=trust,
            durability=durability,
            emotional_weight=emotional_weight,
            importance=compute_importance(emotional_weight),
        )], session_id=session_id, created_at=created_at)
        logger.info("Added note %s for peer %s", note.id, peer_id)
        return note

    async def settle_word(
        self, peer_id: str, note_id: str, word: str, answer: str,
        place: int | None = None, settled_by: str = "agent",
    ) -> Note:
        """Record what a word in a memory means, once the user has said it.

        For a memory marked "unclear", such as "It's rusty" when "it" could be the car or
        the bike. **The answer has to come from the user.** Never call this with a guess of
        your own, however likely it seems: ask, or leave the word open.

        Safe to call twice, and with another answer if the user changes theirs. From then
        on the memory is found and understood by the answer, and what was concluded from
        another reading is withdrawn. The user's own words are never changed.

        Args:
            peer_id: Whose memory it is.
            note_id: The memory, from `settle_with` in a search result.
            word: The unclear word, such as "it". A pointing word that nobody marked can
                be settled too: "she" in "she called again".
            answer: One of the meanings ("the bike"), or the user's own words if it was
                none of them ("my old scooter").
            place: Only if `settle_with` holds one: where the word stands, when the same
                word means different things in one memory.
            settled_by: Who passed the answer on: "agent", or "user" for a tap in the app.

        Returns:
            The memory as it is understood now, in `clear_text`.

        Raises:
            ValueError: If there is no such memory or word, or the answer names nothing. The
                message says what to do instead.
        """
        return await self._writer.settle(peer_id, note_id, word, answer, place, settled_by)

    async def delete_note(self, note_id: str) -> bool:
        """Delete a note and its vectors. Returns whether the note existed.

        This removes the note only. The message it came from stays.
        """
        deleted = await self._sqlite.delete_note(note_id)
        if deleted:
            try:
                for vector_id in (note_id, when_vector_id(note_id)):
                    await asyncio.to_thread(self._zvec.delete, vector_id)
            except Exception:
                logger.warning("Note %s is deleted but its vectors are not", note_id)
        return deleted

    # ── Forgetting ─────────────────────────────────────────────────

    async def preview_forget(
        self, peer_id: str, *, note_id: str | None = None, session_id: str | None = None
    ) -> ForgetPreview:
        """List everything that forgetting a memory or a conversation would erase.

        Changes nothing. Call this first when the user wants something forgotten, and show
        them the result: `text` is ready to be read, and the lists hold the same as data.
        They need to see it because more goes than the one memory: the sentences it came
        from, other memories from those sentences, what was concluded from them, and what
        was learned there about how the user likes to work.
        `stays` and `not_erased` say what will be left.

        Args:
            peer_id: Whose memory it is.
            note_id: One memory, from a search result. For a conclusion, give the memories
                it rests on.
            session_id: A whole conversation instead, such as a memory's `session_id`.

        Returns:
            The lists, and the `confirm_code` that forget() asks for.

        Raises:
            ValueError: If there is nothing like that to forget. The message says what to
                do instead.
            RuntimeError: If this server's SQLite is too old to erase anything for good.
        """
        return await self._forgetter.preview(peer_id, note_id, session_id, self._readers())

    async def forget(
        self, peer_id: str, *, note_id: str | None = None, session_id: str | None = None,
        confirm_code: str,
    ) -> ForgetReport:
        """Erase a memory or a conversation for good, once the user has said yes to the list.

        **Only after the user has seen what preview_forget() lists and has confirmed it.**
        Asking for something to be forgotten is not yet that confirmation. This cannot be
        undone. To replace something wrong, record a correction instead: that keeps the
        old version.

        Args:
            peer_id: Whose memory it is.
            note_id: The same memory as in the preview.
            session_id: Or the same conversation. It is gone afterwards: a conversation
                that is still going on needs a new session.
            confirm_code: From the preview the user confirmed.

        Returns:
            What was erased, and in `not_erased` what the user has to see to themselves.
            Tell them that part. `is_finished` is false if something is left on the disk
            until the next start.

        Raises:
            ValueError: If the code does not fit, because the memory has changed since the
                preview. Nothing is forgotten then. Show the user a new preview and ask again.
            RuntimeError: If this server's SQLite is too old to erase anything for good.
        """
        return await self._forgetter.forget(
            peer_id, note_id, session_id, confirm_code, self._readers()
        )

    def _readers(self) -> list[str]:
        """Return the names of the LLM providers in use, which have read messages."""
        gemini = ["gemini"] if isinstance(self._dreamer_backend, GeminiClient) else []
        return [*self._gates, *gemini]

    async def requeue_failed_messages(self) -> int:
        """Retry messages whose processing ran out of attempts.

        Call this after fixing the cause, such as a wrong API key or an empty
        balance. The worker picks the messages up again. Returns how many of them
        had not been turned into notes.
        """
        for task_type in (TASK_INDEX_MESSAGE, TASK_INDEX_NOTES):
            await self._sqlite.requeue_dead_letter_tasks(task_type)
        return sum([
            await self._sqlite.requeue_dead_letter_tasks(task_type)
            for task_type in (TASK_DERIVE, TASK_DERIVE_VERBATIM)
        ])

    # ── Retrieval (Phase 3) ──────────────────────────────────────

    async def retrieve(
        self, query: str, peer_id: str, limit: int = 10
    ) -> list[RetrievalResult]:
        """Run the full retrieval pipeline with scoring and dedup."""
        return await self._retriever.retrieve(query, peer_id, limit=limit)

    # ── Reflective retrieval (Phase 6) ─────────────────────────────

    async def retrieve_reflective(
        self, query: str, peer_id: str, limit: int = 10
    ) -> ReflectiveResult:
        """Retrieve with adaptive routing, escalating complex queries to MemR3.

        Simple queries cost one standard retrieval and return with
        `is_complex=False`. Complex ones run the bounded retrieve/reflect loop.
        Without the LLM provider's API key the reflect step is unavailable and the
        loop stops after its first pass.
        """
        return await self._reflective.retrieve(query, peer_id, limit=limit)

    # ── Dreamer (Phase 5) ──────────────────────────────────────────

    @property
    def can_dream(self) -> bool:
        """Whether the Dreamer has a provider to run on."""
        return self._dreamer is not None

    async def run_dreamer_cycle(
        self, peer_id: str, skip: Collection[str] = ()
    ) -> CycleResult:
        """Run a Dreamer background processing cycle for a peer.

        One cycle takes a limited number of notes. `notes_waiting` tells how many
        are left. `skip` holds notes to leave out, such as those that just failed.

        Raises:
            RuntimeError: If no Dreamer provider had an API key at initialization.
        """
        if self._dreamer is None:
            raise RuntimeError(
                "Dreamer not available (GEMINI_API_KEY not set, and no API key for "
                "the configured LLM provider)"
            )
        return await self._dreamer.run_cycle(peer_id, skip)

    async def get_entity_graph(self, peer_id: str) -> dict:
        """Return entity graph data for a peer.

        Returns:
            Dict with 'entities' (list of dicts) and 'communities' (list of lists).
        """
        await self._magma_graph.load(peer_id)
        communities = self._magma_graph.get_communities(peer_id)
        entities = await self._sqlite.get_entities_for_peer(peer_id)
        return {"entities": entities, "communities": communities}

    async def get_static_profile(self, peer_id: str) -> PeerCard:
        """Return the Peer Card: what an agent should always know about a peer.

        Built from the live statements each time, without a model. render_peer_card()
        turns it into text for one.
        """
        return await build_peer_card(self._sqlite, peer_id, all_quotes=True)

    async def count_statements(self, peer_id: str) -> int:
        """Count the live statements that the Dreamer drew about a peer."""
        return len(await self._sqlite.get_statements(peer_id))

    async def has_statements_on(self, note_id: str) -> bool:
        """Whether a live statement rests on this note."""
        found = await self._sqlite.get_statements_on(note_id)
        return any(not s.is_invalidated for s in found)

    async def with_evidence(self, notes: list[Note]) -> list[RetrievalResult]:
        """Wrap notes as results with what is around them, and statements with their evidence."""
        results = await add_sources(self._sqlite, [unscored(n) for n in notes])
        return await add_evidence(self._sqlite, results)

    # ── Behavioral memory (Phase 7) ────────────────────────────────

    async def get_context(self, query: str, peer_id: str) -> MemoryContext:
        """Return what an agent should know to answer a message. No model is called.

        Put `system_block` into the system prompt. It holds the user's limits, how they like
        to work, and how to use memory, and stays the same from message to message, so it can
        be cached. Put `message_block` next to the message: what memory holds about it. The
        code in brackets before a line is the ID for settle_word(), preview_forget(),
        record_feedback() and dismiss_behavior().

        Args:
            query: What the user just wrote.
            peer_id: Whose memory it is.

        Returns:
            Both blocks, and the same as data. `failed` names the searches that did not work.

        Raises:
            Exception: If the user's limits or guidelines cannot be read. A block without
                them would look complete.
        """
        return await self._context.build(query, peer_id)

    async def search_behavioral(
        self, query: str, peer_id: str, limit: int = BEHAVIOR_SEARCH_LIMIT
    ) -> list[BehavioralResult]:
        """Search how the user reacted in situations like this one, the best match first.

        get_context() shows the few that matter for a message. This is for an agent that
        wants more. Guidelines are not among them: see get_guidelines().
        """
        embedding = await asyncio.to_thread(self._embedder.embed_query, query)
        return await self._behavior.search(embedding, peer_id, limit)

    async def get_guidelines(self, peer_id: str) -> list[Guideline]:
        """Return how the user likes to work whatever the topic, with the reactions behind it."""
        return await self._behavior.guidelines(peer_id)

    async def confirm_behavior(self, peer_id: str, behavior_id: str) -> BehavioralNote:
        """Always tell agents something that was concluded about how the user likes to work.

        **Only when the user says that it should always hold.** It joins the guidelines at
        once and stays one until the user dismisses it or states a rule against it. Safe to
        call twice.

        Args:
            peer_id: Whose memory it is.
            behavior_id: From the brackets before a line of get_context(), if the line says
                when it was last seen. One reaction by itself cannot be confirmed.

        Raises:
            ValueError: If there is no such conclusion. The message says what to do instead.
        """
        return await self._behavior.confirm(peer_id, behavior_id)

    async def dismiss_behavior(self, peer_id: str, behavior_id: str) -> BehavioralNote:
        """Stop following something that was concluded about how the user likes to work.

        **Only when the user says that it is not so.** It is gone from every context at once
        and is not concluded again from the same or similar reactions. Nothing is erased: for
        that, forget the conversation. Safe to call twice.

        Args:
            peer_id: Whose memory it is.
            behavior_id: From the brackets before a line of get_context(), or
                `inference_id` of a guideline.

        Raises:
            ValueError: If there is no such note. The message says what to do instead.
        """
        return await self._behavior.dismiss(peer_id, behavior_id)

    # ── Feedback (Phase 6) ─────────────────────────────────────────

    async def record_feedback(
        self,
        peer_id: str,
        session_id: str | None,
        note_ids: list[str],
        feedback_type: str,
        correction_text: str | None = None,
        query: str | None = None,
    ) -> FeedbackEvent | Note:
        """Record user feedback over surfaced notes and update their Q-values.

        Args:
            peer_id: Peer the feedback belongs to.
            session_id: Session the feedback occurred in, if any.
            note_ids: Notes that were surfaced. For corrections, the first ID
                is the note being corrected.
            feedback_type: One of "thumbs_up", "thumbs_down", "correction",
                "implicit_positive", "implicit_negative".
            correction_text: Replacement content — required for corrections.
            query: The question the notes were surfaced for. A thumb given with
                one counts only for questions like it.

        Returns:
            The replacement Note for corrections, otherwise the FeedbackEvent.

        Raises:
            ValueError: On an unknown feedback_type, or a correction missing
                note_ids or correction_text.
        """
        if feedback_type == FEEDBACK_TYPE_THUMBS_UP:
            return await self._feedback.record_thumbs_up(
                peer_id, session_id, note_ids, query
            )

        if feedback_type == FEEDBACK_TYPE_THUMBS_DOWN:
            return await self._feedback.record_thumbs_down(
                peer_id, session_id, note_ids, query
            )

        if feedback_type == FEEDBACK_TYPE_IMPLICIT_POSITIVE:
            return await self._feedback.record_implicit(
                peer_id, session_id, note_ids, FEEDBACK_SIGNAL_POSITIVE
            )

        if feedback_type == FEEDBACK_TYPE_IMPLICIT_NEGATIVE:
            return await self._feedback.record_implicit(
                peer_id, session_id, note_ids, FEEDBACK_SIGNAL_NEGATIVE
            )

        if feedback_type == FEEDBACK_TYPE_CORRECTION:
            if not note_ids:
                raise ValueError("Correction feedback requires a note ID to correct")
            if not correction_text:
                raise ValueError("Correction feedback requires correction_text")
            return await self._feedback.record_correction(
                peer_id, session_id, note_ids[0], correction_text
            )

        raise ValueError(f"Unknown feedback_type {feedback_type!r}")

    async def get_feedback_history(
        self, peer_id: str, limit: int = FEEDBACK_HISTORY_LIMIT
    ) -> list[FeedbackEvent]:
        """Return the peer's most recent feedback events, newest first."""
        return await self._feedback.get_feedback_history(peer_id, limit=limit)

    # ── Search ─────────────────────────────────────────────────────

    async def search_messages(
        self,
        query: str,
        peer_id: str,
        limit: int = RAW_MESSAGE_RESULTS,
        exclude: list[Note] | tuple[Note, ...] = (),
    ) -> list[MessageResult]:
        """Search what the user wrote, whether or not notes were made of it.

        Messages come back exactly as written, each with what corrected it. Pass
        the notes already found as `exclude` to leave out what they say. The
        scores cannot be compared with those of notes.
        """
        return await self._message_search.search(query, peer_id, limit, exclude)

    async def search_keyword(
        self, query: str, peer_id: str, limit: int = 20
    ) -> list[Note]:
        """Find notes with any telling word of the query, best match first."""
        fts_query = build_fts_query(query)
        if not fts_query:
            return []
        results = await self._sqlite.fts_search(fts_query, peer_id, limit)
        return [note for note, _ in results]

    async def search_vector(
        self, query: str, peer_id: str, top_k: int = 20
    ) -> list[tuple[Note, float]]:
        """Semantic vector search over the peer's live notes."""
        query_embedding = await asyncio.to_thread(self._embedder.embed_query, query)
        return await search_live_notes(
            self._sqlite, self._zvec, query_embedding, peer_id, top_k
        )

    async def search_hybrid(
        self, query: str, peer_id: str, limit: int = 10
    ) -> list[tuple[Note, float]]:
        """Hybrid search combining keyword + vector via Reciprocal Rank Fusion."""
        candidates = limit * 3

        kw_results, vec_results = await asyncio.gather(
            self.search_keyword(query, peer_id, limit=candidates),
            self.search_vector(query, peer_id, top_k=candidates),
        )

        rrf_scores: dict[str, float] = {}
        note_map: dict[str, Note] = {}

        for rank, note in enumerate(kw_results, start=1):
            rrf_scores[note.id] = rrf_scores.get(note.id, 0.0) + 1.0 / (RRF_K + rank)
            note_map[note.id] = note

        for rank, (note, _score) in enumerate(vec_results, start=1):
            rrf_scores[note.id] = rrf_scores.get(note.id, 0.0) + 1.0 / (RRF_K + rank)
            note_map[note.id] = note

        sorted_ids = sorted(rrf_scores, key=lambda nid: rrf_scores[nid], reverse=True)
        return [(note_map[nid], rrf_scores[nid]) for nid in sorted_ids[:limit]]
