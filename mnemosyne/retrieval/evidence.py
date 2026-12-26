"""Puts a Dreamer statement and the user's own words behind it into one result."""

from mnemosyne.config import EVIDENCE_SHOWN
from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import Evidence, Note, RetrievalResult
from mnemosyne.retrieval.render import days_of


def _root(note: Note) -> str:
    """Return the ID that a note shares with its merged copies."""
    return note.canonical_note_id or note.id


async def fold(db: SQLiteStore, results: list[RetrievalResult]) -> list[RetrievalResult]:
    """Leave out the notes that a statement among the results rests on.

    They are shown with the statement, which takes the better of the two places, so the
    other place goes to the next result. Of two statements on one note, the first gets
    its place. Safe to repeat.
    """
    statements = [r for r in results if r.note.statement_kind is not None]
    if not statements:
        return results
    missing = [r.note.id for r in statements if not r.evidence]
    fetched = await db.get_evidence(missing) if missing else {}
    behind = {r.note.id: r.evidence or fetched.get(r.note.id, []) for r in statements}
    owners: dict[str, list[str]] = {}
    for result in statements:
        for evidence in behind[result.note.id]:
            owners.setdefault(_root(evidence.note), []).append(result.note.id)

    by_id = {r.note.id: r for r in results}
    scores = {r.note.id: r.score for r in statements}
    found: set[str] = set()
    order: dict[str, None] = {}  # note IDs, the first mention of each counts
    for result in results:
        note_id = result.note.id
        if note_id not in behind and _root(result.note) in owners:
            found.add(_root(result.note))
            note_id = owners[_root(result.note)][0]
            scores[note_id] = max(scores[note_id], result.score)
        order[note_id] = None

    folded: list[RetrievalResult] = []
    for note_id in order:
        result = by_id[note_id]
        if note_id in behind:
            evidence = [
                e.model_copy(update={"was_found": e.was_found or _root(e.note) in found})
                for e in behind[note_id]
            ]
            result = result.model_copy(update={
                "score": scores[note_id],
                "evidence": sorted(evidence, key=lambda e: not e.was_found),
            })
        folded.append(result)
    return folded


async def add_evidence(db: SQLiteStore, results: list[RetrievalResult]) -> list[RetrievalResult]:
    """Give each statement its quotes with their dates, and what speaks against them.

    A conflict is looked up now and not written into the statement, because it can come
    long after it, and because no model should decide who is right.
    """
    missing = [r.note.id for r in results if r.note.statement_kind and not r.evidence]
    fetched = await db.get_evidence(missing) if missing else {}
    behind = {
        r.note.id: r.evidence or fetched.get(r.note.id, [])
        for r in results if r.note.statement_kind
    }
    notes = {e.note.id: e.note for evidence in behind.values() for e in evidence}
    if not notes:
        return results
    replaced = await db.get_replacements(list(notes))
    opposing = await db.get_opposing(list(notes))
    days = await days_of(db, [
        *notes.values(),
        *(n for others in opposing.values() for n in others),
        *(p.note for r in replaced.values() for p in r.parts),
    ])

    def _dated(evidence: Evidence) -> Evidence:
        """Add the day, and which of the words were replaced since."""
        parts = replaced[evidence.note.id].parts if evidence.note.id in replaced else []
        return evidence.model_copy(update={
            "said_on": days[evidence.note.id],
            "replaced_parts": [
                {"quote": p.quote, "on": days[p.note.id]} for p in parts if p.quote
            ],
        })

    complete = []
    for result in results:
        evidence = behind.get(result.note.id)
        if evidence:
            own = {_root(e.note) for e in evidence}
            against = {
                _root(n): n for e in evidence for n in opposing.get(e.note.id, ())
                if _root(n) not in own
            }
            result = result.model_copy(update={
                "evidence": [_dated(e) for e in evidence],
                "said_otherwise": [
                    {"quote": n.content, "on": days[n.id]}
                    for n in sorted(against.values(), key=lambda n: n.created_at)
                ],
            })
        complete.append(result)
    return complete


def shown_notes(results: list[RetrievalResult]) -> list[Note]:
    """Return the notes whose words are visible in these results."""
    return [
        note for r in results
        for note in (r.note, *(e.note for e in r.evidence[:EVIDENCE_SHOWN]))
    ]
