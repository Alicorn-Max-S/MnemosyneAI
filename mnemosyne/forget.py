"""Erases what the user said, from every place that holds it.

Correcting a memory keeps the old one. Forgetting does not: the words go from the stored
message, and with them the notes, vectors, conclusions, tasks and ratings that repeat
them. `preview()` lists all of it first, and `forget()` erases exactly what was listed.

Whoever adds a place that holds what the user said has to add it here. The unique-word
test in tests/test_forget.py fails until then.
"""

import asyncio
import hashlib
import json
import logging
import math
import os
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone

from mnemosyne.behavior.store import KIND_DIRECT, BehaviorStore
from mnemosyne.config import (
    CONTEXT_TURN_MAX_CHARS,
    DERIVE_MAX_ATTEMPTS,
    EXTRACT_MAX_CHARS,
    FORGET_MIN_SQLITE,
    FORGET_PREVIEW_LINES,
    FORGET_SIMILAR_SHOWN,
    FORGOTTEN_CHAR,
    NOTE_TYPE_INFERENCE,
    RECENCY_SIMILARITY_THRESHOLD,
    TASK_INDEX_MESSAGE,
    WEB_DREAM_FILE,
)
from mnemosyne.db.migrations import find_backups
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import (
    BehavioralNote,
    ForgetItem,
    ForgetPreview,
    ForgetReport,
    Message,
    Note,
    NotErased,
    Session,
)
from mnemosyne.pipeline.note_writer import NoteWriter
from mnemosyne.retrieval.render import days_of
from mnemosyne.utils.clear import content_words
from mnemosyne.utils.dates import event_in_words, local_time
from mnemosyne.utils.quotes import Span, find_quote, trim
from mnemosyne.utils.text import hide_forgotten, is_forgotten, shorten, split_sentences
from mnemosyne.utils.unclear import fill_in
from mnemosyne.vectors.notes import search_live_notes, when_vector_id
from mnemosyne.vectors.zvec_store import ZvecStore

logger = logging.getLogger(__name__)

# Set together with the rows that go, and cleared when the files are clean as well.
UNFINISHED_FLAG = "unfinished_forget"
# How many messages before a user message the Extractor and the Scorer read with it.
_TURNS_READ = 2


@dataclass
class _Plan:
    """Everything that goes or changes, found out without changing anything."""

    peer_id: str
    session: Session | None = None                                 # if it goes as a whole
    notes: dict[str, Note] = field(default_factory=dict)
    statements: dict[str, Note] = field(default_factory=dict)
    messages: dict[str, Message] = field(default_factory=dict)     # touched or deleted
    spans: dict[str, list[Span]] = field(default_factory=dict)     # what is overwritten
    changes: dict[str, tuple[Note, dict]] = field(default_factory=dict)
    lost_titles: set[str] = field(default_factory=set)             # sessions that stay
    # By session: words that only the erased text had there.
    gone: dict[str, set[str]] = field(default_factory=dict)
    behaviors: dict[str, BehavioralNote] = field(default_factory=dict)
    kept_behaviors: list[BehavioralNote] = field(default_factory=list)  # of the same sessions

    @property
    def code(self) -> str:
        """A short code that differs as soon as anything else would go."""
        what = json.dumps([
            sorted(self.notes), sorted(self.statements), sorted(self.messages),
            sorted((i, sorted(s)) for i, s in self.spans.items()), sorted(self.changes),
            sorted(self.behaviors),
        ])
        return hashlib.sha256(what.encode()).hexdigest()[:12]

    def left_of(self, message: Message) -> str:
        """Return the text a message has afterwards, "" if it is deleted."""
        if message.id not in self.messages:
            return message.content
        if self.session is not None and message.session_id == self.session.id:
            return ""
        text = message.content
        for start, end in self.spans[message.id]:
            text = text[:start] + FORGOTTEN_CHAR * (end - start) + text[end:]
        return text

    def words_of(self, message: Message) -> list[str]:
        """Return the parts of a message that go."""
        if self.session is not None and message.session_id == self.session.id:
            return [message.content]
        return [message.content[start:end] for start, end in self.spans[message.id]]


def _marks(items: Iterable) -> str:
    """Return the placeholders for a list of SQL parameters."""
    return ", ".join("?" for _ in items)


class Forgetter:
    """Finds and erases every trace of a note or a conversation."""

    def __init__(
        self,
        db: SQLiteStore,
        zvec: ZvecStore,
        zvec_messages: ZvecStore,
        writer: NoteWriter,
        data_dir: str,
    ) -> None:
        """Initialize with every store that holds what the user said."""
        self._db = db
        self._zvec = zvec
        self._zvec_messages = zvec_messages
        self._writer = writer
        self._data_dir = data_dir
        self._behavior = BehaviorStore(db)

    # ── What the caller uses ────────────────────────────────────────

    async def preview(
        self, peer_id: str, note_id: str | None, session_id: str | None,
        providers: Iterable[str] = (),
    ) -> ForgetPreview:
        """List what forgetting would erase. See MemoryAPI.preview_forget()."""
        plan = await self._plan(peer_id, note_id, session_id)
        days = await days_of(self._db, [
            *plan.notes.values(), *plan.statements.values(),
            *(note for note, _ in plan.changes.values()),
        ])

        def _item(note: Note, day: str | None = None, why: str | None = None) -> ForgetItem:
            """Describe a note."""
            return ForgetItem(
                said_on=day or days[note.id], words=note.content, meaning=note.clear_text,
                note_id=note.id, why=why,
            )

        words = [
            ForgetItem(
                said_on=local_time(m.created_at, m.metadata.get("timezone")).date().isoformat(),
                words=hide_forgotten(part), message_id=m.id,
            )
            for m in sorted(plan.messages.values(), key=lambda m: m.created_at)
            if m.role == "user" for part in plan.words_of(m)
        ] + [_item(n) for n in plan.notes.values() if n.source_message_id is None]
        kept = await self._behavior_items(
            plan.kept_behaviors, "it was learned elsewhere in the same conversation"
        )
        preview = ForgetPreview(
            note_id=note_id, session_id=session_id,
            title=plan.session and plan.session.metadata.get("title"),
            words=words,
            notes=[_item(n) for n in plan.notes.values()],
            conclusions=[_item(n) for n in plan.statements.values()],
            changed=[_item(n) for n, _ in plan.changes.values()],
            behaviors=await self._behavior_items(plan.behaviors.values()),
            counts_again=[_item(n, day) for n, day in await self._counts_again(plan)],
            stays=[
                *(_item(n, day, why) for n, day, why in await self._stays(plan, note_id)), *kept,
            ],
            not_erased=await self._not_erased(plan, providers),
            confirm_code=plan.code,
        )
        return preview.model_copy(update={"text": _preview_text(preview)})

    async def forget(
        self, peer_id: str, note_id: str | None, session_id: str | None, confirm_code: str,
        providers: Iterable[str] = (),
    ) -> ForgetReport:
        """Erase what the preview with this code listed. See MemoryAPI.forget()."""
        async with self._db.vector_lock:
            async with self._db.transaction():
                plan = await self._plan(peer_id, note_id, session_id)
                if plan.code != confirm_code:
                    raise ValueError(
                        "Nothing was forgotten, because what would go is not what the preview "
                        "with this code listed. Call preview_forget() again, show the user the "
                        "new list, and ask them again"
                    )
                await self._erase_rows(plan)
                await self._db.set_flag(UNFINISHED_FLAG, True)
                self._db.erasures += 1
            problem = await self._erase_files()
        changed = await self._db.get_notes_by_ids(list(plan.changes))
        await self._writer.index(list(changed.values()))

        deleted = 0 if plan.session is None else sum(
            m.session_id == plan.session.id for m in plan.messages.values()
        )
        report = ForgetReport(
            note_ids=list(plan.notes), conclusion_ids=list(plan.statements),
            changed_note_ids=list(plan.changes), behavior_ids=list(plan.behaviors),
            messages_deleted=deleted,
            messages_overwritten=len(plan.messages) - deleted,
            not_erased=await self._not_erased(plan, providers),
            is_finished=problem is None,
        )
        logger.info(
            "Forgot %d notes and %d conclusions, deleted %d messages and overwrote %d",
            len(plan.notes), len(plan.statements), deleted, report.messages_overwritten,
        )
        return report.model_copy(update={"text": _report_text(report, problem)})

    async def finish(self) -> None:
        """Clean the files, if a forget() was cut off after its rows were gone."""
        if await self._db.has_flag(UNFINISHED_FLAG):
            async with self._db.vector_lock:
                await self._erase_files()

    # ── What goes ───────────────────────────────────────────────────

    async def _notes_where(self, condition: str, *params: object) -> dict[str, Note]:
        """Fetch notes by ID. `condition` is SQL from this file, never input."""
        cursor = await self._db.connection.execute(
            f"SELECT * FROM notes WHERE {condition} ORDER BY created_at, id", params
        )
        return {row["id"]: Note.from_row(dict(row)) for row in await cursor.fetchall()}

    async def _plan(self, peer_id: str, note_id: str | None, session_id: str | None) -> _Plan:
        """Work out everything that goes or changes. Changes nothing.

        Raises:
            ValueError: If there is nothing like that to forget, with what to do instead.
            RuntimeError: If this SQLite cannot overwrite what it deletes.
        """
        if sqlite3.sqlite_version_info < FORGET_MIN_SQLITE:
            raise RuntimeError(
                f"Nothing was forgotten: SQLite {sqlite3.sqlite_version} leaves deleted words "
                f"in the file. Forgetting needs {'.'.join(map(str, FORGET_MIN_SQLITE))} or newer"
            )
        if (note_id is None) == (session_id is None):
            raise ValueError("Say what to forget: either a note_id or a session_id")
        plan = _Plan(peer_id)
        if session_id is not None:
            plan.session = await self._db.get_session(session_id)
            if plan.session is None or plan.session.peer_id != peer_id:
                raise ValueError(
                    f"There is no conversation {session_id!r} of this person. A memory's "
                    "session_id names the one it is from. It may be forgotten already"
                )
            plan.messages = {m.id: m for m in await self._db.get_messages(session_id)}
            start = await self._notes_where(
                """session_id = ? OR source_message_id IN (
                       SELECT id FROM messages WHERE session_id = ?)""",
                session_id, session_id,
            )
        else:
            start = await self._start_from(peer_id, note_id)
        await self._add_versions(plan, start)
        await self._add_sentences(plan)
        await self._add_changes(plan)
        await self._add_statements(plan)
        await self._add_behaviors(plan)
        return plan

    async def _start_from(self, peer_id: str, note_id: str) -> dict[str, Note]:
        """Return a note and those that say it word for word the same.

        Raises:
            ValueError: If there is none, or if it is a conclusion with words behind it.
        """
        note = await self._db.get_note(note_id)
        if note is None or note.peer_id != peer_id:
            raise ValueError(
                f"There is no memory {note_id!r} of this person. It may be forgotten already. "
                "Search for it again to get its ID"
            )
        if note.note_type == NOTE_TYPE_INFERENCE:
            behind = await self._notes_where(
                """id IN (SELECT target_note_id FROM links
                          WHERE link_type = 'derived_from' AND source_note_id = ?)""", note_id,
            )
            if behind:
                raise ValueError(
                    f"Memory {note_id!r} is a conclusion. It goes when the words it rests on "
                    f"are forgotten: preview_forget() with note_id {' or '.join(map(repr, behind))}. "
                    "If only the conclusion is wrong, correct it instead"
                )
        return await self._group([note_id])

    async def _group(self, note_ids: list[str]) -> dict[str, Note]:
        """Return notes with all that were merged with them, invalidated ones included."""
        marks = _marks(note_ids)
        return await self._notes_where(
            f"""COALESCE(canonical_note_id, id) IN (
                    SELECT COALESCE(canonical_note_id, id) FROM notes WHERE id IN ({marks}))""",
            *note_ids,
        )

    async def _add_versions(self, plan: _Plan, start: dict[str, Note]) -> None:
        """Add the notes, and the versions the user had corrected before.

        Without its correction, "rent is $900" would be found again as if it held. A later
        correction stays: whoever removes the wrong $900 must not lose the right $1400.
        """
        found = dict(start)
        latest = list(start)
        while latest:
            marks = _marks(latest)
            older = await self._notes_where(
                f"""invalidated_by IN ({marks})
                    OR id IN (SELECT correction_of FROM notes WHERE id IN ({marks}))""",
                *latest, *latest,
            )
            older = await self._group(list(older)) if older else {}
            latest = [i for i in older if i not in found]
            found |= older
        for note in found.values():
            kind = plan.statements if note.note_type == NOTE_TYPE_INFERENCE else plan.notes
            kind[note.id] = note

    async def _add_sentences(self, plan: _Plan) -> None:
        """Find the sentences that go, and every other note that shares one of them."""
        own = plan.session and plan.session.id
        done: set[str] = set()
        while left := [n for n in plan.notes.values() if n.id not in done]:
            done |= {n.id for n in left}
            ids = {n.source_message_id for n in left} - {None}
            messages = await self._db.get_messages_by_ids(list(ids))
            for note in left:
                message = messages.get(note.source_message_id)
                if message is None or message.session_id == own:
                    continue
                plan.messages[message.id] = message
                spans = set(plan.spans.get(message.id, ())) | set(_sentences_of(message, note))
                plan.spans[message.id] = sorted(spans)
            for message_id in ids & plan.spans.keys():
                for other in await self._db.get_notes_from_message(message_id):
                    is_hit = other.source_start is None or any(
                        other.source_start < end and start < other.source_end
                        for start, end in plan.spans[message_id]
                    )
                    if is_hit and other.note_type != NOTE_TYPE_INFERENCE:
                        plan.notes.setdefault(other.id, other)

    # ── What changes in the notes that stay ─────────────────────────

    async def _add_changes(self, plan: _Plan) -> None:
        """Find the notes that stay, but in which a model used the words that go.

        Those are the notes that quote the message, and those whose message the models read
        together with it. An unrelated note that happens to share a word is left alone.
        """
        if not plan.messages:
            return
        erased: set[str] = set()
        for message in plan.messages.values():
            if message.role == "user":
                erased |= set().union(*map(content_words, plan.words_of(message)))
        texts = {m.id: plan.left_of(m) for m in plan.messages.values()}

        marks = _marks(texts)
        read_with = set(texts)
        for message in plan.messages.values():
            cursor = await self._db.connection.execute(
                """SELECT id FROM messages
                   WHERE session_id = ? AND rowid > (SELECT rowid FROM messages WHERE id = ?)
                   ORDER BY rowid LIMIT ?""",
                (message.session_id, message.id, _TURNS_READ),
            )
            read_with |= {row["id"] for row in await cursor.fetchall()}
        tied = await self._notes_where(
            f"""note_type != 'inference' AND (
                    source_message_id IN ({_marks(read_with)})
                    OR context_message_id IN ({marks}) OR outcome_message_id IN ({marks})
                    OR EXISTS (
                        SELECT 1 FROM json_each(notes.unclear) AS word,
                                      json_each(word.value, '$.meanings') AS meaning
                        WHERE json_extract(meaning.value, '$.message_id') IN ({marks})))""",
            *read_with, *texts, *texts, *texts,
        )
        still_said: dict[str | None, set[str]] = {None: set()}
        sessions = {n.session_id for n in tied.values()} | {
            m.session_id for m in plan.messages.values()
        }
        for session_id in sessions - {None}:
            still_said[session_id] = set().union(*(
                content_words(plan.left_of(m))
                for m in await self._db.get_messages(session_id) if m.role == "user"
            ))
        for note in tied.values():
            if note.id not in plan.notes:
                gone = erased - content_words(note.content) - still_said[note.session_id]
                if fields := _without(note, texts, gone):
                    plan.changes[note.id] = (note, fields)

        for session_id in {m.session_id for m in plan.messages.values()}:
            plan.gone[session_id] = erased - still_said[session_id]
            session = await self._db.get_session(session_id)
            said = f"{session.metadata.get('title') or ''} {session.summary or ''}"
            if content_words(said) & plan.gone[session_id]:
                plan.lost_titles.add(session_id)

    async def _add_statements(self, plan: _Plan) -> None:
        """Add every conclusion that rests on what goes, also those withdrawn long ago.

        And those that rest on a sentence next to it, or on a note that was understood
        through it: the Dreamer read the forgotten words with them.
        """
        behind = set(plan.notes) | {
            i for i, (_, fields) in plan.changes.items() if {"clear_text", "unclear"} & set(fields)
        }
        for message_id, spans in plan.spans.items():
            for note in await self._db.get_notes_from_message(message_id):
                if note.passage_start is not None and any(
                    note.passage_start < end and start < note.passage_end for start, end in spans
                ):
                    behind.add(note.id)
        latest = [*behind, *plan.statements]
        while latest:
            found = await self._notes_where(
                f"""note_type = ? AND id IN (
                        SELECT source_note_id FROM links
                        WHERE link_type = 'derived_from' AND target_note_id IN ({_marks(latest)}))""",
                NOTE_TYPE_INFERENCE, *latest,
            )
            latest = [i for i in found if i not in plan.statements]
            plan.statements |= found

    async def _add_behaviors(self, plan: _Plan) -> None:
        """Add what was seen of the user's reactions there, and what was concluded from it.

        The reviewer read the whole conversation. Of one that stays, a note goes if the
        moment it is about holds erased words, from the user's request to their reaction,
        or if it uses a word that only the erased text had. The others are listed, so that
        whoever confirms can choose the whole conversation instead.
        """
        sessions = {m.session_id for m in plan.messages.values()}
        if plan.session is not None:
            sessions.add(plan.session.id)
        order = {
            session_id: [
                (m.id, m.role, m.created_at) for m in await self._db.get_messages(session_id)
            ] for session_id in sessions
        }
        for note in await self._behavior.list_notes(plan.peer_id, KIND_DIRECT, sessions):
            texts = (note.trigger, note.behavior, note.reaction, note.lesson,
                     note.behavior_quote, note.reaction_quote)
            if (
                plan.session is not None
                or _moment(note, order[note.session_id]) & plan.messages.keys()
                or content_words(" ".join(filter(None, texts))) & plan.gone[note.session_id]
            ):
                plan.behaviors[note.id] = note
            else:
                plan.kept_behaviors.append(note)
        if plan.behaviors:
            cursor = await self._db.connection.execute(
                f"""SELECT * FROM behavioral_notes WHERE id IN (
                        SELECT inference_id FROM behavioral_evidence
                        WHERE relation = 'supports' AND direct_id IN ({_marks(plan.behaviors)}))
                    ORDER BY created_at, id""",
                list(plan.behaviors),
            )
            for row in await cursor.fetchall():
                plan.behaviors[row["id"]] = BehavioralNote.from_row(dict(row))

    # ── What the user should know ───────────────────────────────────

    async def _behavior_items(
        self, notes: Iterable[BehavioralNote], why: str | None = None
    ) -> list[ForgetItem]:
        """Describe behavioral notes, by what was learned."""
        notes = list(notes)
        messages = await self._db.get_messages_by_ids([
            n.behavior_message_id for n in notes if n.behavior_message_id is not None
        ])
        return [
            ForgetItem(
                said_on=local_time(
                    n.created_at, n.behavior_message_id in messages
                    and messages[n.behavior_message_id].metadata.get("timezone") or None,
                ).date().isoformat(),
                words=n.lesson, behavior_id=n.id, why=why,
            ) for n in notes
        ]

    async def _counts_again(self, plan: _Plan) -> list[tuple[Note, str]]:
        """Return what only the forgotten notes had replaced, each with its day."""
        if not plan.notes:
            return []
        marks = _marks(plan.notes)
        found = await self._notes_where(
            f"""is_invalidated = 0 AND id NOT IN ({marks})
                AND id IN (SELECT target_note_id FROM links
                           WHERE link_type = 'supersedes' AND source_note_id IN ({marks}))""",
            *plan.notes, *plan.notes,
        )
        replaced = await self._db.get_replacements(list(found))
        notes = [
            n for n in found.values()
            if n.id not in replaced or all(p.note.id in plan.notes for p in replaced[n.id].parts)
        ]
        days = await days_of(self._db, notes)
        return [(n, days[n.id]) for n in notes]

    async def _stays(self, plan: _Plan, note_id: str | None) -> list[tuple[Note, str, str]]:
        """Return the memories that stay although they are about the same, and why."""
        going = [*plan.notes, *plan.statements]
        if not going:
            return []
        found = [
            (n, "it corrected what is forgotten, and holds now")
            for n in (await self._notes_where(
                f"correction_of IN ({_marks(going)}) AND is_invalidated = 0", *going
            )).values()
            if n.id not in plan.notes
        ]
        known = {n.id for n, _ in found} | set(going)
        vector = note_id and (await asyncio.to_thread(self._zvec.fetch, [note_id])).get(note_id)
        if vector:
            alike = await search_live_notes(
                self._db, self._zvec, vector, plan.peer_id, FORGET_SIMILAR_SHOWN, text_only=True,
                keep=lambda n: n.id not in known, min_score=RECENCY_SIMILARITY_THRESHOLD,
            )
            found += [(n, "it says something similar") for n, _ in alike]
        days = await days_of(self._db, [n for n, _ in found])
        return [(n, days[n.id], why) for n, why in found]

    async def _not_erased(self, plan: _Plan, providers: Iterable[str]) -> list[NotErased]:
        """Return the places out of reach, only those that apply here."""
        found = []
        for path, expires in sorted(find_backups(self._db.db_path).items()):
            found.append(NotErased(
                what=f"The backup {os.path.basename(path)}, made before an upgrade",
                until=datetime.fromtimestamp(expires, timezone.utc).date().isoformat(),
                you_can="delete the file from the data folder on the server if it should go sooner",
            ))
        if replies := await self._replies(plan):
            count = "One reply" if len(replies) == 1 else f"{len(replies)} replies"
            found.append(NotErased(
                what=f"{count} of the assistant in the same conversation that may repeat it",
                you_can="forget the whole conversation", message_ids=replies,
            ))
        if names := sorted(set(providers)):
            found.append(NotErased(
                what=f"What {' and '.join(n.title() for n in names)} received to read your messages",
                you_can="ask them to delete it. How long they keep it is in their terms",
            ))
        if any(m.source for m in plan.messages.values()):
            found.append(NotErased(
                what="The export it was imported from, and the original conversation there",
                you_can="delete both yourself",
            ))
        found.append(NotErased(
            what="Copies or snapshots of the server, and freed disk space until it is used again",
            you_can="delete copies you made. Freed space cannot be read through the app",
        ))
        return found

    async def _replies(self, plan: _Plan) -> list[str]:
        """Return the assistant's messages that share half the telling words of a sentence."""
        sentences = [
            (m.session_id, words) for m in plan.messages.values() if m.id in plan.spans
            for part in plan.words_of(m) if (words := content_words(part))
        ]
        found = []
        for session_id in dict.fromkeys(s for s, _ in sentences):
            for message in await self._db.get_messages(session_id):
                said = content_words(message.content) if message.role != "user" else set()
                if message.id not in plan.messages and any(
                    len(words & said) >= math.ceil(len(words) / 2)
                    for s, words in sentences if s == session_id
                ):
                    found.append(message.id)
        return found

    # ── Erasing ─────────────────────────────────────────────────────

    async def _erase_rows(self, plan: _Plan) -> None:
        """Delete and overwrite everything in the database. Runs inside a transaction."""
        db = self._db.connection
        going = [*plan.statements, *plan.notes]
        marks = _marks(going)
        await db.execute(
            f"""UPDATE feedback_events SET query = NULL, correction_text = NULL
                WHERE EXISTS (SELECT 1 FROM json_each(note_ids) WHERE value IN ({marks}))""",
            going,
        )
        # Holds a vector of the notes it names.
        await db.execute(
            f"""DELETE FROM agent_topic_tracker
                WHERE json_valid(topic_cluster) AND EXISTS (
                    SELECT 1 FROM json_each(topic_cluster, '$.note_ids') WHERE value IN ({marks}))""",
            going,
        )
        # What else a conclusion rested on goes back to the Dreamer.
        await db.execute(
            f"""UPDATE notes SET dreamed_at = NULL
                WHERE is_invalidated = 0 AND id IN (
                    SELECT COALESCE(n.canonical_note_id, n.id)
                    FROM links JOIN notes AS n ON n.id = target_note_id
                    WHERE link_type = 'derived_from' AND source_note_id IN ({_marks(plan.statements)}))""",
            list(plan.statements),
        )
        for note in plan.notes.values():
            if note.canonical_note_id is not None and note.canonical_note_id not in plan.notes:
                await db.execute(
                    "UPDATE notes SET evidence_count = MAX(evidence_count - 1, 1) WHERE id = ?",
                    (note.canonical_note_id,),
                )
        for note_id in going:
            await self._db.delete_note(note_id)
        for note, fields in plan.changes.values():
            await db.execute("DELETE FROM colbert_tokens WHERE note_id = ?", (note.id,))
            await db.execute("DELETE FROM entity_mentions WHERE note_id = ?", (note.id,))
            await self._db.update_note(note.id, zvec_id=None, **fields)
        await self._erase_behaviors(plan)
        await self._erase_messages(plan)

    async def _erase_behaviors(self, plan: _Plan) -> None:
        """Delete behavioral notes with their vectors, and everything that names them.

        What else a conclusion rested on has no evidence row left then, by which the
        distiller knows that it is unused, and is looked at again. Not if the user had
        dismissed the conclusion: its text goes, since it may hold the words, so nothing
        would keep the same reactions from leading there once more. They are dismissed
        with it, unless they support something else.
        """
        db = self._db.connection
        ids = list(plan.behaviors)
        marks = _marks(ids)
        for status, change in (
            ("dismissed", "status = 'dismissed'"), ("active", "distilled_at = NULL"),
        ):
            await db.execute(
                f"""UPDATE behavioral_notes SET {change}
                    WHERE id IN (
                        SELECT e.direct_id FROM behavioral_evidence AS e
                        JOIN behavioral_notes AS i ON i.id = e.inference_id
                        WHERE e.relation = 'supports' AND i.status = ? AND i.id IN ({marks}))
                      AND id NOT IN ({marks})
                      AND (? = 'active' OR id NOT IN (
                        SELECT e.direct_id FROM behavioral_evidence AS e
                        JOIN behavioral_notes AS i ON i.id = e.inference_id
                        WHERE e.relation = 'supports' AND i.status = 'active'))""",
                [status, *ids, *ids, status],
            )
        await db.execute(f"DELETE FROM behavioral_guidelines WHERE inference_id IN ({marks})", ids)
        await db.execute(
            f"""DELETE FROM behavioral_evidence
                WHERE inference_id IN ({marks}) OR direct_id IN ({marks})""", [*ids, *ids],
        )
        await db.execute(f"DELETE FROM behavioral_notes WHERE id IN ({marks})", ids)
        if plan.session is not None:
            await db.execute(
                "DELETE FROM session_reviews WHERE session_id = ?", (plan.session.id,)
            )
            await db.execute(
                "DELETE FROM review_failures WHERE session_id = ?", (plan.session.id,)
            )

    async def _erase_messages(self, plan: _Plan) -> None:
        """Overwrite or delete the messages, with their chunks, tasks and conversation."""
        db = self._db.connection
        ids = list(plan.messages)
        await db.execute(f"DELETE FROM message_chunks WHERE message_id IN ({_marks(ids)})", ids)
        for message_id in plan.spans:
            left = plan.left_of(plan.messages[message_id])
            await db.execute("UPDATE messages SET content = ? WHERE id = ?", (left, message_id))
            if not is_forgotten(left):
                await self._db.enqueue_task(
                    TASK_INDEX_MESSAGE, {"message_id": message_id},
                    max_attempts=DERIVE_MAX_ATTEMPTS,
                )
        for session_id in plan.lost_titles:
            await db.execute(
                """UPDATE sessions SET summary = NULL, metadata = json_remove(metadata, '$.title')
                   WHERE id = ?""", (session_id,),
            )
        await self._erase_tasks(plan)
        if plan.session is not None:
            session = plan.session
            await db.execute("DELETE FROM feedback_events WHERE session_id = ?", (session.id,))
            await db.execute("DELETE FROM messages WHERE session_id = ?", (session.id,))
            await db.execute("DELETE FROM sessions WHERE id = ?", (session.id,))
            if session.source is not None:
                await db.execute(
                    "INSERT OR IGNORE INTO forgotten_sources VALUES (?, ?, ?)",
                    (session.peer_id, session.source, session.source_id),
                )

    async def _erase_tasks(self, plan: _Plan) -> None:
        """Take the words out of the queue, which keeps a copy also when a task is done."""
        db = self._db.connection
        ids = list(plan.messages)
        marks = _marks(ids)
        cursor = await db.execute(
            f"""SELECT id, payload FROM task_queue
                WHERE json_extract(payload, '$.message_id') IN ({marks})
                   OR json_extract(payload, '$.session_id') = ?
                   OR EXISTS (SELECT 1 FROM json_each(payload, '$.preceding_turns') AS turn
                              WHERE json_extract(turn.value, '$.id') IN ({marks}))""",
            [*ids, plan.session and plan.session.id, *ids],
        )
        texts = {m.id: plan.left_of(m) for m in plan.messages.values()}
        for row in await cursor.fetchall():
            payload = json.loads(row["payload"])
            if plan.session is not None and (
                payload.get("session_id") == plan.session.id
                or payload.get("message_id") in plan.messages.keys() - plan.spans.keys()
            ):
                await db.execute("DELETE FROM task_queue WHERE id = ?", (row["id"],))
                continue
            if "content" in payload and payload["message_id"] in texts:
                payload["content"] = shorten(texts[payload["message_id"]], EXTRACT_MAX_CHARS)
            for turn in payload.get("preceding_turns", ()):
                if turn["id"] in texts:
                    turn["content"] = shorten(texts[turn["id"]], CONTEXT_TURN_MAX_CHARS)
            await db.execute(
                "UPDATE task_queue SET payload = ?, error = NULL WHERE id = ?",
                (json.dumps(payload), row["id"]),
            )

    async def _erase_files(self) -> str | None:
        """Clean the files after the rows are gone. Returns what is left to do, or None.

        Needs only what is still in the database, so it can be repeated after a crash.
        """
        db = self._db.connection
        cursor = await db.execute(
            "SELECT id, context_description FROM notes WHERE zvec_id IS NOT NULL"
        )
        keep = []
        for row in await cursor.fetchall():
            keep.append(row["id"])
            if (row["context_description"] or "").strip():
                keep.append(when_vector_id(row["id"]))
        cursor = await db.execute("SELECT id FROM message_chunks")
        chunks = [row["id"] for row in await cursor.fetchall()]
        try:
            await asyncio.to_thread(self._zvec.rebuild, keep)
            await asyncio.to_thread(self._zvec_messages.rebuild, chunks)
            await asyncio.to_thread(self._clean_dream_file)
        except Exception:
            logger.exception("Could not clean the files after forgetting")
            return "The search index could not be cleaned. That is tried again at the next start."
        await self._db.set_flag(UNFINISHED_FLAG, False)
        if not await self._db.checkpoint():
            await self._db.set_flag(UNFINISHED_FLAG, True)
            return (
                "Another program is reading the database, so the words are still in its log "
                "file. They go when it stops, at the latest at the next start."
            )
        return None

    def _clean_dream_file(self) -> None:
        """Drop the error text of the last Dreamer run: a provider may quote a message."""
        path = os.path.join(self._data_dir, WEB_DREAM_FILE)
        if not os.path.exists(path):
            return
        with open(path, encoding="utf-8") as file:
            last = json.load(file)
        for key in ("error", "stopped"):
            if last.get(key):
                last[key] = "The last run ended early."
        with open(path, "w", encoding="utf-8") as file:
            json.dump(last, file)


# ── Helpers ─────────────────────────────────────────────────────────


def _sentences_of(message: Message, note: Note) -> list[Span]:
    """Return the sentences a note comes from, without the blanks around them.

    A note that an old version put in its own words says no place, so all of its message
    goes.
    """
    text = message.content
    if note.source_start is None:
        spans = [(0, len(text))]
    else:
        spans = [
            (a, b) for a, b in split_sentences(text) if a < note.source_end and note.source_start < b
        ]
    return [trim(text, a, b) for a, b in spans]


def _moment(note: BehavioralNote, messages: list[tuple[str, str, str]]) -> set[str]:
    """Return the messages a behavioral note is about: request, answer and reaction.

    Args:
        note: A direct note.
        messages: ID, role and time of each message of its conversation, in order.
    """
    places = {message_id: i for i, (message_id, _, _) in enumerate(messages)}
    first = places[note.behavior_message_id]
    if note.source_message_id is not None:
        last = places[note.source_message_id]
    else:  # only signals, up to the time of the last one
        last = max(i for i, (_, _, at) in enumerate(messages) if at <= note.created_at)
    while first > 0 and messages[first][1] != "user":
        first -= 1
    return {message_id for message_id, _, _ in messages[first:last + 1]}


def _without(note: Note, texts: dict[str, str], gone: set[str]) -> dict[str, object]:
    """Return the fields of a note that change when it loses what came from other words.

    Args:
        note: A note that stays.
        texts: What is left of each message that is overwritten or deleted.
        gone: Words that only the forgotten text had, as far as this note is concerned.
    """
    def _is_gone(text: str) -> bool:
        """Whether a model's words use what is forgotten."""
        return bool(content_words(text) & gone)

    fields: dict[str, object] = {}
    if note.context_message_id in texts and (
        not note.context_quote or note.context_quote not in texts[note.context_message_id]
    ):
        fields |= {"context_message_id": None, "context_quote": None}
    # The reply itself stays, and the report names it. No memory repeats it.
    if note.outcome_quote and (note.outcome_message_id in texts or _is_gone(note.outcome_quote)):
        fields |= {"outcome_message_id": None, "outcome_quote": None}

    lost: set[str] = set()
    words = []
    for word in note.unclear:
        kept = [
            m for m in word.meanings
            if m.message_id not in texts or find_quote(texts[m.message_id], m.text)
        ]
        lost |= {m.text for m in word.meanings if m not in kept}
        if word.answer is None:
            still_open = len(kept) > 1
        else:
            still_open = word.answer not in lost and not _is_gone(word.answer)
        if still_open:
            words.append(word.model_copy(update={"meanings": kept}))
    if words != note.unclear:
        fields["unclear"] = words
    if note.clear_text and ("unclear" in fields or _is_gone(note.clear_text)):
        fields["clear_text"] = fill_in(note.content, words)

    dates: set[str] = set()
    if note.event_quote and note.source_message_id in texts and (
        note.event_quote not in texts[note.source_message_id]
    ):
        dates.add(event_in_words(note.event_start, note.event_end))
        fields |= {"event_start": None, "event_end": None, "event_quote": None}
    line = note.context_description or ""
    parts = [
        part for a, b in split_sentences(line)
        if not _is_gone(part := line[a:b]) and part.strip().rstrip(".") not in dates
    ]
    if "".join(parts) != line:
        fields["context_description"] = "".join(parts).strip() or None
    for name in ("keywords", "tags"):
        values = getattr(note, name)
        kept_values = [v for v in values if v not in lost and not _is_gone(v)]
        if kept_values != values:
            fields[name] = kept_values
    return {k: v for k, v in fields.items() if v != getattr(note, k)}


def _count(number: int, one: str, many: str) -> str:
    """Return a number with its noun."""
    return f"{number} {one if number == 1 else many}"


def _list(title: str, items: list[ForgetItem]) -> list[str]:
    """Return a heading with the total and the first few items, a line each."""
    if not items:
        return []
    lines = [f"{title} ({len(items)}):"]
    for item in items[:FORGET_PREVIEW_LINES]:
        words = shorten(item.words, CONTEXT_TURN_MAX_CHARS)
        meaning = f" (meaning: {item.meaning})" if item.meaning else ""
        why = f" ({item.why})" if item.why else ""
        lines.append(f'- {item.said_on}: "{words}"{meaning}{why}')
    if len(items) > FORGET_PREVIEW_LINES:
        lines.append(f"- and {len(items) - FORGET_PREVIEW_LINES} more")
    return lines


def _out_of_reach(places: list[NotErased]) -> list[str]:
    """Return what cannot be erased, a line each."""
    return ["What this cannot erase:"] + [
        f"- {p.what}{f' (deleted on {p.until})' if p.until else ''}. You can {p.you_can}."
        for p in places
    ]


def _preview_text(preview: ForgetPreview) -> str:
    """Return a preview as text to show the user."""
    whole = f'The whole conversation "{preview.title}" goes.' if preview.title else (
        "The whole conversation goes."
    )
    return "\n".join([
        "Nothing has been forgotten yet. Forgetting cannot be undone.",
        *([whole] if preview.session_id else []),
        *_list("These words are erased", preview.words),
        *_list("These memories go", preview.notes),
        *_list("These conclusions go, because they rest on those words", preview.conclusions),
        *_list("These observations of how you like to work go as well", preview.behaviors),
        *_list("These memories stay, but lose what came from those words", preview.changed),
        *_list("These count as current again", preview.counts_again),
        *_list("These stay", preview.stays),
        *_out_of_reach(preview.not_erased),
    ])


def _report_text(report: ForgetReport, problem: str | None) -> str:
    """Return a report as text to show the user."""
    gone = [_count(len(report.note_ids), "memory", "memories")]
    if report.conclusion_ids:
        gone.append(_count(len(report.conclusion_ids), "conclusion", "conclusions"))
    if report.behavior_ids:
        gone.append(_count(
            len(report.behavior_ids), "observation of how you like to work",
            "observations of how you like to work",
        ))
    if report.messages_deleted:
        gone.append(_count(report.messages_deleted, "message", "messages"))
    text = [f"Forgotten: {', '.join(gone)}."]
    if report.messages_overwritten:
        text.append(
            f"The words were erased from {_count(report.messages_overwritten, 'message', 'messages')}."
        )
    if problem:
        text.append(problem)
    return "\n".join([*text, *_out_of_reach(report.not_erased)])
