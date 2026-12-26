"""Data models for Mnemosyne."""

import json
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from mnemosyne.utils.clear import is_covered


class Peer(BaseModel):
    """A user or agent that interacts with the memory system."""

    id: str
    name: str
    peer_type: str = "user"
    created_at: str
    metadata: dict = Field(default_factory=dict)

    @classmethod
    def from_row(cls, row: dict) -> "Peer":
        """Construct from an aiosqlite Row dict."""
        data = dict(row)
        if isinstance(data.get("metadata"), str):
            data["metadata"] = json.loads(data["metadata"])
        return cls(**data)


class Session(BaseModel):
    """A conversation session with a peer."""

    id: str
    peer_id: str
    started_at: str
    ended_at: str | None = None
    summary: str | None = None
    metadata: dict = Field(default_factory=dict)

    @classmethod
    def from_row(cls, row: dict) -> "Session":
        """Construct from an aiosqlite Row dict."""
        data = dict(row)
        if isinstance(data.get("metadata"), str):
            data["metadata"] = json.loads(data["metadata"])
        return cls(**data)


class Message(BaseModel):
    """A single message within a session."""

    id: str
    session_id: str
    peer_id: str
    role: str
    content: str
    trust: str = "user"
    created_at: str
    metadata: dict = Field(default_factory=dict)

    @classmethod
    def from_row(cls, row: dict) -> "Message":
        """Construct from an aiosqlite Row dict."""
        data = dict(row)
        if isinstance(data.get("metadata"), str):
            data["metadata"] = json.loads(data["metadata"])
        return cls(**data)


class Note(BaseModel):
    """A memory note — the core unit of the memory system."""

    id: str
    peer_id: str
    session_id: str | None = None
    source_message_id: str | None = None
    content: str
    context_description: str | None = None
    keywords: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    note_type: str = "observation"
    provenance: str = "organic"
    durability: str = "contextual"
    emotional_weight: float = 0.5
    importance: float = 0.0
    confidence: float = 0.8
    evidence_count: int = 1
    unique_sessions_mentioned: int = 1
    q_value: float = 0.0
    access_count: int = 0
    last_accessed_at: str | None = None
    times_surfaced: int = 0
    decay_score: float = 1.0
    is_buffered: bool = True
    canonical_note_id: str | None = None
    is_invalidated: bool = False
    invalidated_by: str | None = None
    correction_of: str | None = None
    dreamed_at: str | None = None
    source_start: int | None = None
    source_end: int | None = None
    passage_start: int | None = None
    passage_end: int | None = None
    context_message_id: str | None = None
    context_quote: str | None = None
    trust: str = "user"
    event_start: str | None = None
    event_end: str | None = None
    event_quote: str | None = None
    clear_text: str | None = None
    statement_kind: str | None = None  # "fact", "rule" or "pattern" for the Dreamer's own
    card_section: str | None = None    # its place on the Peer Card, if it has one
    created_at: str
    updated_at: str
    zvec_id: str | None = None

    @property
    def search_text(self) -> str:
        """What a note is found and compared by: its clear version, if it has one.

        `content` stays the evidence. "I'm saving for a new one" means something
        else each time it is said.
        """
        return self.clear_text or self.content

    @classmethod
    def from_row(cls, row: dict) -> "Note":
        """Construct from an aiosqlite Row dict."""
        data = dict(row)
        if isinstance(data.get("keywords"), str):
            data["keywords"] = json.loads(data["keywords"])
        if isinstance(data.get("tags"), str):
            data["tags"] = json.loads(data["tags"])
        # SQLite stores bools as 0/1
        if "is_buffered" in data:
            data["is_buffered"] = bool(data["is_buffered"])
        if "is_invalidated" in data:
            data["is_invalidated"] = bool(data["is_invalidated"])
        return cls(**data)


class NewNote(BaseModel):
    """What a caller decides about a note that is about to be stored."""

    model_config = ConfigDict(extra="forbid")

    content: str
    source_start: int | None = None
    source_end: int | None = None
    passage_start: int | None = None
    passage_end: int | None = None
    context_message_id: str | None = None
    context_quote: str | None = None
    context_description: str | None = None
    keywords: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    note_type: str = "observation"
    provenance: str = "organic"
    trust: str = "user"
    durability: str = "contextual"
    emotional_weight: float = 0.5
    importance: float = 0.0
    confidence: float = 0.8
    is_buffered: bool = True
    correction_of: str | None = None
    event_start: str | None = None
    event_end: str | None = None
    event_quote: str | None = None
    clear_text: str | None = None
    statement_kind: str | None = None
    card_section: str | None = None
    zvec_id: str | None = None


class Link(BaseModel):
    """A typed relationship between two notes."""

    id: str
    source_note_id: str
    target_note_id: str
    link_type: str
    strength: float = 0.5
    created_at: str
    metadata: dict = Field(default_factory=dict)

    @classmethod
    def from_row(cls, row: dict) -> "Link":
        """Construct from an aiosqlite Row dict."""
        data = dict(row)
        if isinstance(data.get("metadata"), str):
            data["metadata"] = json.loads(data["metadata"])
        return cls(**data)


@dataclass
class ReplacedPart:
    """The words of a note that no longer hold, or None for all, and what replaced them."""

    quote: str | None
    note: Note


@dataclass
class Replacement:
    """What replaced a note. Its parts are in the order in which they were replaced."""

    parts: list[ReplacedPart] = field(default_factory=list)
    # Where each part led in the end: the note that holds now, newest first.
    newest: list[Note] = field(default_factory=list)
    # The note after which nothing of the old one was left, or None while a part holds.
    ended_by: Note | None = None
    _quotes: dict[str, list[str]] = field(default_factory=dict)  # by the text they are from

    def add(self, content: str, quote: str | None, note: Note) -> None:
        """Add the next replacement of a note, or of a copy with other words."""
        self.parts.append(ReplacedPart(quote, note))
        quotes = self._quotes.setdefault(content, [])
        if quote is not None:
            quotes.append(quote)
        if self.ended_by is None and (quote is None or is_covered(content, quotes)):
            self.ended_by = note

    @property
    def is_whole(self) -> bool:
        """Whether nothing of the note still holds."""
        return self.ended_by is not None


class TaskItem(BaseModel):
    """A task in the background processing queue."""

    id: str
    task_type: str
    payload: dict = Field(default_factory=dict)
    status: str = "pending"
    priority: int = 0
    attempts: int = 0
    max_attempts: int = 3
    error: str | None = None
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    next_attempt_at: str | None = None

    @classmethod
    def from_row(cls, row: dict) -> "TaskItem":
        """Construct from an aiosqlite Row dict."""
        data = dict(row)
        if isinstance(data.get("payload"), str):
            data["payload"] = json.loads(data["payload"])
        return cls(**data)


class Evidence(BaseModel):
    """A note that a Dreamer statement rests on, with the words that show it."""

    note: Note
    quote: str                        # exact words from note.content
    disputed_by: str | None = None    # the assistant's words against it
    # Set by retrieval/evidence.py.
    was_found: bool = False           # the search found the note itself, too
    said_on: str | None = None
    replaced_parts: list[dict[str, str]] = Field(default_factory=list)  # {"quote", "on"}


class RetrievalResult(BaseModel):
    """A scored retrieval result with full scoring breakdown."""

    note: Note
    score: float
    composite_score: float = 0.0
    rrf_score: float
    decay_strength: float
    provenance_weight: float
    fatigue_factor: float
    inference_discount: float
    colbert_score: float | None = None
    q_value_boost: float = 0.0
    agent_topic_penalty: float = 1.0
    source: str
    # Set by retrieval/replacements.py. Days are ISO dates where the user was.
    replaced_by: str | None = None   # ID of the newest note that replaced it
    replaced_on: str | None = None   # None while a part of it still holds
    replaced_parts: list[dict[str, str]] = Field(default_factory=list)  # {"quote", "on"}
    conflicts_with: list[str] = Field(default_factory=list)  # IDs of other results
    conflict_days: list[str] = Field(default_factory=list)
    # Read from the source message; see retrieval/render.py.
    said_on: str | None = None
    passage: str | None = None
    passage_corrected_on: str | None = None
    passage_replaced_on: str | None = None
    context_role: str | None = None  # who wrote the words in the note's context quote
    # What a Dreamer statement rests on, first what the search found, then the newest.
    evidence: list[Evidence] = Field(default_factory=list)
    # What the user also said against that evidence: {"quote", "on"}.
    said_otherwise: list[dict[str, str]] = Field(default_factory=list)


class MessageResult(BaseModel):
    """A raw message found by search, exactly as it was written."""

    message_id: str
    created_at: str
    trust: str
    excerpt: str
    is_excerpt: bool = False  # the message is longer than the excerpt
    score: float
    # What to read first: notes that corrected it, newest first, or else a later
    # message that opens like a correction. The second is only a guess.
    replaced_by: list[Note] = Field(default_factory=list)
    change: str | None = None        # "corrected" or "replaced"
    changed_on: str | None = None
    is_partly_changed: bool = False  # the excerpt says more than what was changed
    said_on: str | None = None
    followed_by: "MessageResult | None" = None


class ReflectiveResult(BaseModel):
    """The outcome of a MemR3 reflective retrieval, with its evidence trail."""

    results: list[RetrievalResult] = Field(default_factory=list)
    is_complex: bool = False
    iterations: int = 0
    evidence: dict[str, str] = Field(default_factory=dict)
    gaps: list[str] = Field(default_factory=list)
    messages: list[MessageResult] = Field(default_factory=list)
    not_found: bool = False  # the reflect step found no answer to any part of the question
    latency_ms: float = 0.0


class PeerCard(BaseModel):
    """What an agent should always know about a peer, by section."""

    sections: dict[str, list[RetrievalResult]] = Field(default_factory=dict)


class FeedbackEvent(BaseModel):
    """A recorded user feedback signal over a set of surfaced notes."""

    id: str
    peer_id: str
    session_id: str | None = None
    note_ids: list[str] = Field(default_factory=list)
    feedback_type: str
    correction_text: str | None = None
    query: str | None = None
    created_at: str

    @classmethod
    def from_row(cls, row: dict) -> "FeedbackEvent":
        """Construct from an aiosqlite Row dict."""
        data = dict(row)
        if isinstance(data.get("note_ids"), str):
            data["note_ids"] = json.loads(data["note_ids"])
        return cls(**data)
