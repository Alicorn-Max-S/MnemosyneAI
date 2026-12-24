"""FastAPI app exposing one person's memory to a browser, behind a bearer token."""

import asyncio
import logging
import os
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from mnemosyne.api.memory_api import MemoryAPI
from mnemosyne.config import (
    DEFAULT_DATA_DIR,
    FEEDBACK_TYPE_CORRECTION,
    WEB_MAX_TEXT_CHARS,
    WEB_MIN_TOKEN_CHARS,
    WEB_NOTES_LIMIT,
    WEB_PEER_NAME,
    WEB_SHUTDOWN_GRACE_SECONDS,
    WEB_TOKEN_FILE,
    WEB_WORKER_POLL_INTERVAL,
)
from mnemosyne.models import Note
from mnemosyne.vectors.embedder import Embedder

logger = logging.getLogger(__name__)

_INDEX_HTML = Path(__file__).with_name("index.html")


class RememberRequest(BaseModel):
    """Text to store as memory."""

    text: str = Field(min_length=1, max_length=WEB_MAX_TEXT_CHARS)
    verbatim: bool = False


class RecallRequest(BaseModel):
    """A question to run against memory."""

    query: str = Field(min_length=1, max_length=WEB_MAX_TEXT_CHARS)
    limit: int = Field(default=10, ge=1, le=30)


class FeedbackRequest(BaseModel):
    """A thumb or a correction on one recalled note."""

    note_id: str
    kind: Literal["thumbs_up", "thumbs_down", "correction"]
    correction: str | None = Field(default=None, max_length=WEB_MAX_TEXT_CHARS)


def _note_json(note: Note) -> dict:
    """Return the note fields the page shows."""
    return note.model_dump(
        include={
            "id", "content", "keywords", "tags", "provenance", "durability",
            "q_value", "is_invalidated", "created_at",
        }
    )


async def _run_worker(worker) -> None:
    """Keep the worker alive: a crash outside a task's own handling restarts it."""
    while True:
        try:
            await worker.run(poll_interval=WEB_WORKER_POLL_INTERVAL)
            return
        except Exception:
            logger.exception("Worker crashed, restarting it")
            await asyncio.sleep(1.0)


def _stored_token(data_dir: str) -> str:
    """Return the token kept in the data dir, creating it on first use."""
    path = Path(data_dir) / WEB_TOKEN_FILE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600)
        path.write_text(secrets.token_urlsafe(24))
        logger.info("Generated an access token in %s", path)
    return path.read_text().strip()


def create_app(
    token: str | None = None,
    data_dir: str | None = None,
    embedder: Embedder | None = None,
) -> FastAPI:
    """Build the app. Token and data dir default to MNEMOSYNE_TOKEN / MNEMOSYNE_DATA_DIR.

    With no token given, one is generated once and kept in the data dir. The app
    holds personal memories, so it never runs unprotected.

    Raises:
        RuntimeError: If the token is too short to be safe.
    """
    data_dir = data_dir or os.environ.get("MNEMOSYNE_DATA_DIR", DEFAULT_DATA_DIR)
    token = token or os.environ.get("MNEMOSYNE_TOKEN") or _stored_token(data_dir)
    if len(token) < WEB_MIN_TOKEN_CHARS:
        raise RuntimeError(
            f"The access token must have at least {WEB_MIN_TOKEN_CHARS} characters"
        )
    expected = f"Bearer {token}".encode()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        api = MemoryAPI(data_dir=data_dir, embedder=embedder)
        await api.initialize()
        peer = next(
            (p for p in await api.list_peers() if p.name == WEB_PEER_NAME), None
        ) or await api.create_peer(WEB_PEER_NAME)
        session = await api.start_session(peer.id)
        app.state.api, app.state.peer_id, app.state.session_id = api, peer.id, session.id

        # A restart usually follows a fix such as a new API key: retry what failed.
        await api.requeue_failed_messages()
        worker = api.create_worker()
        task = asyncio.create_task(_run_worker(worker))
        try:
            yield
        finally:
            # Let the task in hand finish: a claimed task is never re-queued.
            worker.stop()
            with suppress(TimeoutError):
                await asyncio.wait_for(task, WEB_SHUTDOWN_GRACE_SECONDS)
            await api.end_session(session.id)
            await api.close()

    def require_token(request: Request) -> None:
        """Reject requests that do not carry the bearer token."""
        given = request.headers.get("authorization", "").encode()
        if not secrets.compare_digest(given, expected):
            raise HTTPException(401, "Wrong or missing access token")

    app = FastAPI(
        title="Mnemosyne", lifespan=lifespan,
        docs_url=None, redoc_url=None, openapi_url=None,
    )
    router = APIRouter(prefix="/api", dependencies=[Depends(require_token)])

    async def own_note(request: Request, note_id: str) -> Note:
        """Fetch a note of the app's peer, or answer 404."""
        note = await request.app.state.api.get_note(note_id)
        if note is None or note.peer_id != request.app.state.peer_id:
            raise HTTPException(404, "No such memory")
        return note

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        """Serve the page. It holds no data; everything comes from /api."""
        return FileResponse(
            _INDEX_HTML,
            headers={
                "Cache-Control": "no-cache",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
                "X-Robots-Tag": "noindex",
            },
        )

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict:
        """Answer once the models and stores are loaded."""
        return {"ok": True}

    @router.get("/status")
    async def status(request: Request) -> dict:
        """Say whether LLM extraction is available."""
        return {"can_extract": request.app.state.api.can_extract}

    @router.post("/remember", status_code=202)
    async def remember(request: Request, body: RememberRequest) -> dict:
        """Queue text for the write pipeline."""
        state = request.app.state
        text = body.text.strip()
        if not text:
            raise HTTPException(422, "Nothing to remember")
        message_id = await state.api.submit_message(
            state.session_id, state.peer_id, text,
            verbatim=body.verbatim or not state.api.can_extract,
        )
        return {"message_id": message_id}

    @router.get("/remember/{message_id}")
    async def remember_outcome(request: Request, message_id: str) -> dict:
        """Report how far a queued message has got, and the notes it became."""
        task, notes = await request.app.state.api.get_message_outcome(message_id)
        if task is None:
            raise HTTPException(404, "No such message")
        return {
            "status": task.status,
            "error": task.error,
            "notes": [_note_json(n) for n in notes],
        }

    @router.get("/notes")
    async def notes(request: Request) -> list[dict]:
        """List the newest memories, corrected ones included."""
        state = request.app.state
        found = await state.api.list_notes(state.peer_id, limit=WEB_NOTES_LIMIT)
        return [_note_json(n) for n in found]

    @router.post("/recall")
    async def recall(request: Request, body: RecallRequest) -> dict:
        """Search memory through the full routed, reflective pipeline."""
        state = request.app.state
        outcome = await state.api.retrieve_reflective(
            body.query, state.peer_id, limit=body.limit
        )
        return {
            "is_complex": outcome.is_complex,
            "iterations": outcome.iterations,
            "gaps": outcome.gaps,
            "latency_ms": outcome.latency_ms,
            "results": [
                {
                    "note": _note_json(r.note),
                    "source": r.source,
                    "scores": r.model_dump(exclude={"note", "source"}),
                }
                for r in outcome.results
            ],
        }

    @router.post("/feedback")
    async def feedback(request: Request, body: FeedbackRequest) -> dict:
        """Apply a thumb or correction and return the resulting note."""
        state = request.app.state
        await own_note(request, body.note_id)
        correction = (body.correction or "").strip()
        if body.kind == FEEDBACK_TYPE_CORRECTION and not correction:
            raise HTTPException(422, "A correction needs its new text")
        result = await state.api.record_feedback(
            state.peer_id, state.session_id, [body.note_id], body.kind,
            correction_text=correction or None,
        )
        if isinstance(result, Note):
            return _note_json(result)
        return _note_json(await state.api.get_note(body.note_id))

    app.include_router(router)
    return app
