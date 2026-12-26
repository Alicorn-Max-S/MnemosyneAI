"""Puts what holds now before what it replaced, and marks both that and conflicts."""

from mnemosyne.db.sqlite_store import SQLiteStore
from mnemosyne.models import Replacement, RetrievalResult
from mnemosyne.retrieval.render import days_of, unscored

REPLACEMENT_SOURCE = "replacement"


async def arrange(
    db: SQLiteStore, results: list[RetrievalResult], limit: int | None = None
) -> list[RetrievalResult]:
    """Place each replaced note directly after the newest one that replaced it.

    The replacement is brought in if the search missed it, and takes the better of
    the two places. The old note stays: "where did I live before?" needs it. Two
    results that contradict each other are marked. Safe to repeat.
    """
    ids = [r.note.id for r in results]
    replaced = await db.get_replacements(ids)
    by_id = {r.note.id: r for r in results}
    for replacement in replaced.values():
        for note in replacement.newest:
            by_id.setdefault(note.id, unscored(note, REPLACEMENT_SOURCE))
    # A replacement may have lost a part itself.
    replaced |= await db.get_replacements([i for i in by_id if i not in set(ids)])
    conflicts = await db.get_conflicts(list(by_id))

    sources = {
        n.id: n for r in replaced.values()
        for n in [*(p.note for p in r.parts), *([r.ended_by] if r.ended_by else [])]
    } | {i: by_id[i].note for pair in conflicts for i in pair}
    days = await days_of(db, list(sources.values()))

    def _head(note_id: str) -> str:
        """Follow the newest replacements as far as they are here."""
        passed = {note_id}
        while note_id in replaced:
            newest = replaced[note_id].newest[0].id
            if newest in passed or newest not in by_id:
                break
            passed.add(newest)
            note_id = newest
        return note_id

    blocks: dict[str, list[str]] = {}
    for note_id in ids:
        head = _head(note_id)
        block = blocks.setdefault(head, [head])
        newer = [n.id for n in replaced[note_id].newest] if note_id in replaced else []
        block.extend(i for i in (*newer, note_id) if i not in block)

    ordered: dict[str, RetrievalResult] = {}
    for head, block in blocks.items():
        rest = sorted(
            block[1:], key=lambda i: (by_id[i].note.created_at, i), reverse=True
        )
        best = max(by_id[i].score for i in block)
        for note_id in (head, *rest):
            if note_id in ordered:
                continue
            result = by_id[note_id]
            against = sorted({b for a, b in conflicts if a == note_id})
            ordered[note_id] = result.model_copy(update={
                "score": best if note_id == head else result.score,
                **_replacement_fields(replaced.get(note_id), days),
                "conflicts_with": against,
                "conflict_days": sorted({days[i] for i in against}),
            })
    return list(ordered.values())[:limit]


def _replacement_fields(replacement: Replacement | None, days: dict[str, str]) -> dict:
    """Return what a result says about having been replaced."""
    if replacement is None:
        return {"replaced_by": None, "replaced_on": None, "replaced_parts": []}
    return {
        "replaced_by": replacement.newest[0].id,
        "replaced_on": days[replacement.ended_by.id] if replacement.is_whole else None,
        "replaced_parts": [] if replacement.is_whole else [
            {"quote": part.quote, "on": days[part.note.id]} for part in replacement.parts
        ],
    }
