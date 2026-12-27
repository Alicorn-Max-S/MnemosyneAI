"""Data models for Mnemosyne."""

import json
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field, computed_field

from mnemosyne.utils.clear import is_covered
from mnemosyne.utils.text import any_of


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
    source: str | None = None     # the kind of export it came from; None for live data
    source_id: str | None = None  # its ID there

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
    source: str | None = None
    source_id: str | None = None

    @classmethod
    def from_row(cls, row: dict) -> "Message":
        """Construct from an aiosqlite Row dict."""
        data = dict(row)
        if isinstance(data.get("metadata"), str):
            data["metadata"] = json.loads(data["metadata"])
        return cls(**data)


class Meaning(BaseModel):
    """Something a word could stand for, in the words it was said in."""

    text: str
    message_id: str


class UnclearWord(BaseModel):
    """A word of a note that could mean more than one thing, or that the user settled."""

    word: str                # as it stands in the note's content
    places: list[int]        # where it starts there; one answer holds for all of them
    meanings: list[Meaning] = Field(default_factory=list)
    answer: str | None = None      # one of the meanings, or the user's own words
    settled_by: str | None = None  # "user" in the app, "agent" when one passed the answer on
    settled_at: str | None = None

    @property
    def shown(self) -> str:
        """The word as it is asked about: "it", also when it begins a sentence."""
        return self.word if self.word == "I" else self.word[0].lower() + self.word[1:]


class OpenQuestion(BaseModel):
    """What an agent needs to ask about an open word, and to settle it."""

    note_id: str
    word: str
    meanings: list[str]
    settle_with: dict[str, object]  # the method of MemoryAPI, and its arguments but the answer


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
    outcome_message_id: str | None = None
    outcome_quote: str | None = None  # what came of a request, in the assistant's words
    trust: str = "user"
    event_start: str | None = None
    event_end: str | None = None
    event_quote: str | None = None
    clear_text: str | None = None
    statement_kind: str | None = None  # "fact", "rule" or "pattern" for the Dreamer's own
    card_section: str | None = None    # its place on the Peer Card, if it has one
    unclear: list[UnclearWord] = Field(default_factory=list)
    created_at: str
    updated_at: str
    zvec_id: str | None = None

    @property
    def open_words(self) -> list[UnclearWord]:
        """The words that could mean several things and that the user has not settled."""
        return [word for word in self.unclear if word.answer is None]

    @property
    def questions(self) -> list[OpenQuestion]:
        """Its open words, each with how to settle it."""
        words = [w.shown.casefold() for w in self.unclear]
        return [
            OpenQuestion(
                note_id=self.id, word=w.shown, meanings=[m.text for m in w.meanings],
                settle_with={
                    "method": "settle_word", "note_id": self.id, "word": w.shown,
                    # Only where the same word means different things in one note.
                    **({"place": w.places[0]} if words.count(w.shown.casefold()) > 1 else {}),
                },
            )
            for w in self.open_words
        ]

    @property
    def reading(self) -> tuple:
        """How the note is understood now. It changes when the user settles a word."""
        return self.content, self.clear_text, tuple(w.answer for w in self.unclear)

    @property
    def search_text(self) -> str:
        """What a note is found and compared by: its clear version, if it has one.

        A note with an open word is found by everything the word could mean.

        `content` stays the evidence. "I'm saving for a new one" means something
        else each time it is said.
        """
        text = self.clear_text or self.content
        for word in self.open_words:
            text += f" ({any_of([m.text for m in word.meanings])})"
        return text

    @classmethod
    def from_row(cls, row: dict) -> "Note":
        """Construct from an aiosqlite Row dict."""
        data = dict(row)
        if isinstance(data.get("keywords"), str):
            data["keywords"] = json.loads(data["keywords"])
        if isinstance(data.get("tags"), str):
            data["tags"] = json.loads(data["tags"])
        if isinstance(data.get("unclear"), str):
            data["unclear"] = json.loads(data["unclear"])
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
    outcome_message_id: str | None = None
    outcome_quote: str | None = None  # what came of a request, in the assistant's words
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
    unclear: list[UnclearWord] = Field(default_factory=list)
    zvec_id: str | None = None
    dreamed_at: str | None = None  # set from the start for one the Dreamer need not see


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
    title: str | None = None         # of its conversation; mostly written by a model
    passage_corrected_on: str | None = None
    passage_replaced_on: str | None = None
    context_role: str | None = None  # who wrote the words in the note's context quote
    # Open words that stand in the passage only, from the notes next to this one.
    passage_unclear: list[OpenQuestion] = Field(default_factory=list)
    # What a Dreamer statement rests on, first what the search found, then the newest.
    evidence: list[Evidence] = Field(default_factory=list)
    # What the user also said against that evidence: {"quote", "on"}.
    said_otherwise: list[dict[str, str]] = Field(default_factory=list)

    @computed_field
    @property
    def unclear(self) -> list[OpenQuestion]:
        """Every open word in what this result shows, with how to settle it."""
        found = [*self.note.questions, *(q for e in self.evidence for q in e.note.questions)]
        return found + [q for q in self.passage_unclear if q not in found]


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
    unclear: list[OpenQuestion] = Field(default_factory=list)  # open words in the excerpt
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


class BehavioralNote(BaseModel):
    """What the agent did and how the user reacted, or what follows from several of these.

    The vector is left out: only a search needs it.
    """

    id: str
    peer_id: str
    kind: str                       # "direct" or "inference"
    scope: str = "situational"
    status: str = "active"
    valence: str | None = None      # "mistake" or "success"
    context: str | None = None
    trigger: str | None = None
    behavior: str | None = None
    reaction: str | None = None
    behavior_quote: str | None = None
    reaction_quote: str | None = None
    lesson: str
    confirmation: str | None = None
    is_standing_instruction: bool = False
    signals: list[str] = Field(default_factory=list)
    session_id: str | None = None
    behavior_message_id: str | None = None  # the assistant message that holds its quote
    source_message_id: str | None = None    # the user message that holds the reaction
    strength: float = 0.0
    created_at: str                 # when the user reacted
    last_supported_at: str | None = None
    distilled_at: str | None = None  # when the distiller first saw it
    confirmed_at: str | None = None  # when the user said that it always holds
    updated_at: str

    @classmethod
    def from_row(cls, row: dict) -> "BehavioralNote":
        """Construct from an aiosqlite Row dict."""
        data = {name: value for name, value in dict(row).items() if name != "embedding"}
        data["signals"] = json.loads(data["signals"])
        return cls(**data)


class Guideline(BaseModel):
    """A lasting preference about how the user likes to work, with what it rests on."""

    rank: int                       # 1 is the strongest
    inference_id: str               # what dismiss_behavior() takes
    text: str
    trigger: str | None = None      # when it applies, None for always
    strength: float
    is_stale: bool = False          # no support for a while, which is no reason to drop it
    is_confirmed: bool = False      # the user said that it always holds
    contexts: list[str] = Field(default_factory=list)
    sessions: int = 0               # in how many conversations the user showed it
    last_supported_at: str | None = None
    supports: list[BehavioralNote] = Field(default_factory=list)     # the newest first
    contradicts: list[BehavioralNote] = Field(default_factory=list)


class BehavioralResult(BaseModel):
    """A behavioral note found by search."""

    note: BehavioralNote
    similarity: float
    score: float


class MemoryContext(BaseModel):
    """What an agent gets to answer one message."""

    system_block: str               # the same until a cycle, a correction or a dismissal
    message_block: str              # for this message
    memories: list[RetrievalResult] = Field(default_factory=list)
    messages: list[MessageResult] = Field(default_factory=list)
    behaviors: list[BehavioralResult] = Field(default_factory=list)
    guidelines: list[Guideline] = Field(default_factory=list)
    failed: list[str] = Field(default_factory=list)  # "memories", "messages" or "behaviors"
    latency_ms: float = 0.0


# ── Forgetting ──────────────────────────────────────────────────────


class ForgetItem(BaseModel):
    """One thing that forgetting touches, or that is worth knowing because it stays."""

    said_on: str
    words: str
    meaning: str | None = None     # the clear version of the words, if there is one
    note_id: str | None = None
    message_id: str | None = None
    behavior_id: str | None = None  # of a behavioral note, whose lesson is in `words`
    why: str | None = None         # for what stays: why it is listed


class NotErased(BaseModel):
    """A place that forgetting cannot reach."""

    what: str
    until: str | None = None       # the day it goes by itself, if it does
    you_can: str                   # what the user can do about it
    message_ids: list[str] = Field(default_factory=list)


class ForgetPreview(BaseModel):
    """What forget() would erase. Nothing has been changed yet.

    Show the user `text`, or the lists. Call forget() with `confirm_code` only after they
    have said yes to it.
    """

    note_id: str | None = None      # what was asked about
    session_id: str | None = None
    title: str | None = None        # of the conversation; mostly written by a model
    words: list[ForgetItem]         # what is erased from the messages, or typed as a correction
    notes: list[ForgetItem]         # the memories that go
    conclusions: list[ForgetItem]   # what was concluded from them, and goes as well
    changed: list[ForgetItem]       # memories that stay, but lose what came from the words
    behaviors: list[ForgetItem]     # what was learned there about how the user likes to work
    counts_again: list[ForgetItem]  # what a forgotten memory had replaced
    # Its correction, memories that say nearly the same, and what else was learned in the
    # same conversation about how the user likes to work.
    stays: list[ForgetItem]
    not_erased: list[NotErased]
    confirm_code: str
    text: str = ""


class ForgetReport(BaseModel):
    """What forget() erased, and what it could not."""

    note_ids: list[str]             # the memories that are gone
    conclusion_ids: list[str]       # the conclusions that are gone
    changed_note_ids: list[str]     # those that stay without what came from the words
    behavior_ids: list[str] = Field(default_factory=list)  # the behavioral notes that are gone
    messages_deleted: int = 0
    messages_overwritten: int = 0
    not_erased: list[NotErased]
    is_finished: bool               # whether it is gone from the disk as well
    text: str = ""
