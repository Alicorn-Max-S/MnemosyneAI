"""FastAPI app exposing one person's memory to a browser, behind a bearer token."""

import asyncio
import logging
import os
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from mnemosyne.api.memory_api import MemoryAPI
from mnemosyne.config import (
    DEFAULT_DATA_DIR,
    FEEDBACK_TYPE_CORRECTION,
    LLM_JOB_MODELS,
    LLM_JOB_SCORE,
    LLM_SETTINGS_FILE,
    PROFILE_LIMIT_SECTIONS,
    TASK_DERIVE,
    WEB_DREAM_FILE,
    WEB_MAX_TEXT_CHARS,
    WEB_MIN_TOKEN_CHARS,
    WEB_NOTES_LIMIT,
    WEB_PEER_NAME,
    WEB_SHUTDOWN_GRACE_SECONDS,
    WEB_TOKEN_FILE,
    WEB_WORKER_POLL_INTERVAL,
)
from mnemosyne.llm import CHOOSABLE_PROVIDERS, JobChoice, LLMSettings
from mnemosyne.llm.catalog import check_model, list_models
from mnemosyne.llm.settings import provider_for_job
from mnemosyne.models import BehavioralNote, Guideline, MessageResult, Note, RetrievalResult
from mnemosyne.pipeline.deriver import DeriverAPIError, DeriverError
from mnemosyne.pipeline.worker import Pause
from mnemosyne.retrieval.render import describe
from mnemosyne.utils.dates import local_time
from mnemosyne.utils.text import hide_forgotten
from mnemosyne.vectors.embedder import Embedder
from mnemosyne.web.dreams import DreamRunner

logger = logging.getLogger(__name__)

_INDEX_HTML = Path(__file__).with_name("index.html")


class RememberRequest(BaseModel):
    """Text to store as memory."""

    text: str = Field(min_length=1, max_length=WEB_MAX_TEXT_CHARS)
    verbatim: bool = False
    timezone: str | None = Field(default=None, max_length=100)


class RecallRequest(BaseModel):
    """A question to run against memory."""

    query: str = Field(min_length=1, max_length=WEB_MAX_TEXT_CHARS)
    limit: int = Field(default=10, ge=1, le=30)


class FeedbackRequest(BaseModel):
    """A thumb or a correction on one recalled note."""

    note_id: str
    kind: Literal["thumbs_up", "thumbs_down", "correction"]
    correction: str | None = Field(default=None, max_length=WEB_MAX_TEXT_CHARS)
    query: str | None = Field(default=None, min_length=1, max_length=WEB_MAX_TEXT_CHARS)


class SettleRequest(BaseModel):
    """What an unclear word of a memory means."""

    note_id: str
    word: str = Field(min_length=1, max_length=100)
    answer: str = Field(min_length=1, max_length=WEB_MAX_TEXT_CHARS)
    place: int | None = Field(default=None, ge=0)


class ForgetTarget(BaseModel):
    """A memory or a whole conversation."""

    note_id: str | None = None
    session_id: str | None = None


class ForgetRequest(ForgetTarget):
    """What to forget, with the code of the preview that the user confirmed."""

    confirm_code: str = Field(min_length=1, max_length=100)


class DismissRequest(BaseModel):
    """Something about how the user likes to work that is not so."""

    behavior_id: str = Field(min_length=1, max_length=100)


class KeyRequest(BaseModel):
    """A provider's API key to save, or None to remove the saved one."""

    provider: Literal["inworld", "tinker"]
    key: str | None = Field(default=None, max_length=1000, repr=False)


class JobRequest(BaseModel):
    """The model to use for one job, or no provider and model to pick automatically."""

    job: Literal["extract", "score", "reflect", "dream"]
    provider: Literal["inworld", "tinker"] | None = None
    model: str | None = Field(default=None, min_length=1, max_length=200)


class NightlyRequest(BaseModel):
    """Whether the Dreamer runs by itself once a day."""

    on: bool


def _clean_key(pasted: str) -> str:
    """Return a pasted key without the auth word some dashboards copy along.

    Raises:
        HTTPException: If what is left cannot be a key.
    """
    key = pasted.strip().removeprefix("Basic ").removeprefix("Bearer ").strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise HTTPException(422, "That doesn't look like an API key. Copy the whole key and paste it again.")
    return key


def _note_json(note: Note) -> dict:
    """Return the note fields the page shows."""
    return note.model_dump(
        include={
            "id", "content", "clear_text", "correction_of", "keywords", "tags", "provenance", "durability",
            "q_value", "is_invalidated", "created_at", "statement_kind", "unclear",
        }
    )


def _statement_json(result: RetrievalResult) -> dict:
    """Return a note with what is around it, and what it rests on if it is a statement."""
    parts = describe(result)
    return {
        **_note_json(result.note),
        **{name: parts[name] for name in (
            "evidence", "said_otherwise", "answering", "about", "about_pasted", "passage",
            "outcome", "title",
        )},
    }


def _message_json(result: MessageResult) -> dict:
    """Return the fields of a found message that the page shows."""
    return {
        **result.model_dump(exclude={"score", "replaced_by", "followed_by"}),
        "replaced_by": [_note_json(n) for n in result.replaced_by],
        "followed_by": result.followed_by and _message_json(result.followed_by),
    }


def _guideline_json(guideline: Guideline) -> dict:
    """Return a guideline with the reactions behind it, the agent's words and the user's."""
    def _reaction(note: BehavioralNote) -> dict:
        """Return one reaction."""
        return {
            "said_on": local_time(note.created_at).date().isoformat(), "context": note.context,
            "agent_said": hide_forgotten(note.behavior_quote or ""),
            "you_said": hide_forgotten(note.reaction_quote or note.reaction or ""),
            "is_quote": note.reaction_quote is not None,
        }

    return {
        **guideline.model_dump(exclude={"supports", "contradicts"}),
        "supports": [_reaction(n) for n in guideline.supports],
        "contradicts": [_reaction(n) for n in guideline.contradicts],
    }


def _pause_json(pause: Pause | None) -> dict | None:
    """Return why messages wait, for the page to put into words."""
    return pause and {
        "status": pause.status,
        "provider": pause.provider,
        "seconds": max(round(pause.until - time.monotonic()), 0),
    }


def _known_timezone(name: str | None) -> str | None:
    """Return a timezone name if this system knows it. A bad one loses no message."""
    try:
        return name and ZoneInfo(name).key
    except (ValueError, OSError, ZoneInfoNotFoundError):
        logger.warning("Ignoring an unknown timezone from the browser")
        return None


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


def _show_log() -> None:
    """Print what the package logs, unless the program that runs it has set up logging.

    Uvicorn sets it up for itself only. The lines hold counts and IDs and no text of the
    user's, among them the tokens used by each message and Dreamer cycle.
    """
    package = logging.getLogger("mnemosyne")
    if package.hasHandlers():
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    package.addHandler(handler)
    package.setLevel(logging.INFO)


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
    _show_log()
    data_dir = data_dir or os.environ.get("MNEMOSYNE_DATA_DIR", DEFAULT_DATA_DIR)
    token = token or os.environ.get("MNEMOSYNE_TOKEN") or _stored_token(data_dir)
    if len(token) < WEB_MIN_TOKEN_CHARS:
        raise RuntimeError(
            f"The access token must have at least {WEB_MIN_TOKEN_CHARS} characters"
        )
    expected = f"Bearer {token}".encode()
    settings_path = Path(data_dir) / LLM_SETTINGS_FILE

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = LLMSettings.load(settings_path)
        api = MemoryAPI(data_dir=data_dir, embedder=embedder, llm_settings=settings)
        await api.initialize()
        peer = next(
            (p for p in await api.list_peers() if p.name == WEB_PEER_NAME), None
        ) or await api.create_peer(WEB_PEER_NAME)
        session = await api.start_session(peer.id)
        app.state.api, app.state.peer_id, app.state.session_id = api, peer.id, session.id
        app.state.settings = settings
        dreams = app.state.dreams = DreamRunner(
            api, peer.id, Path(data_dir) / WEB_DREAM_FILE
        )

        # A restart usually follows a fix such as a new API key: retry what failed.
        await api.requeue_failed_messages()
        worker = api.create_worker()
        task = asyncio.create_task(_run_worker(worker))
        daily = asyncio.create_task(dreams.run_daily(lambda: app.state.settings.nightly))
        try:
            yield
        finally:
            daily.cancel()
            await dreams.stop()
            # Let the task in hand finish. If it cannot, the next start takes it up.
            worker.stop()
            with suppress(TimeoutError):
                await asyncio.wait_for(task, WEB_SHUTDOWN_GRACE_SECONDS)
            await api.end_session(app.state.session_id)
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
            timezone=_known_timezone(body.timezone),
        )
        return {"message_id": message_id}

    @router.get("/remember/{message_id}")
    async def remember_outcome(request: Request, message_id: str) -> dict:
        """Report how far a queued message has got, and the notes it became."""
        task, notes = await request.app.state.api.get_message_outcome(message_id)
        if task is None:
            raise HTTPException(404, "No such message")
        waits = task.task_type == TASK_DERIVE and task.status == "pending"
        return {
            "status": task.status,
            "error": task.error,
            "paused": _pause_json(request.app.state.api.extraction_pause) if waits else None,
            "notes": [_note_json(n) for n in notes],
        }

    @router.get("/notes")
    async def notes(request: Request) -> list[dict]:
        """List the newest memories, corrected ones included."""
        state = request.app.state
        found = await state.api.list_notes(state.peer_id, limit=WEB_NOTES_LIMIT)
        return [_statement_json(r) for r in await state.api.with_evidence(found)]

    @router.get("/card")
    async def card(request: Request) -> dict:
        """Return the Peer Card: what an agent should always know, by section."""
        state = request.app.state
        found = await state.api.get_static_profile(state.peer_id)
        return {
            "limit_sections": PROFILE_LIMIT_SECTIONS,
            "sections": {
                name: [_statement_json(r) for r in results]
                for name, results in found.sections.items()
            },
        }

    @router.get("/guidelines")
    async def guidelines(request: Request) -> list[dict]:
        """Return how the user likes to work, with the reactions behind each guideline."""
        state = request.app.state
        return [_guideline_json(g) for g in await state.api.get_guidelines(state.peer_id)]

    @router.post("/guidelines/dismiss")
    async def dismiss(request: Request, body: DismissRequest) -> list[dict]:
        """Stop following a guideline, and return those that are left."""
        state = request.app.state
        try:
            await state.api.dismiss_behavior(state.peer_id, body.behavior_id)
        except ValueError:
            raise HTTPException(404, "No such guideline")
        return await guidelines(request)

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
            "not_found": outcome.not_found,
            "latency_ms": outcome.latency_ms,
            "results": [
                {
                    "note": _note_json(r.note),
                    "source": r.source,
                    "scores": r.model_dump(exclude={
                        "note", "source", "said_on", "passage", "passage_corrected_on",
                        "passage_replaced_on", "context_role", "replaced_by", "replaced_on",
                        "replaced_parts", "conflicts_with", "conflict_days", "evidence",
                        "said_otherwise", "passage_unclear", "unclear", "title",
                    }),
                    **describe(r),
                }
                for r in outcome.results
            ],
            "messages": [_message_json(m) for m in outcome.messages],
        }

    @router.post("/feedback")
    async def feedback(request: Request, body: FeedbackRequest) -> dict:
        """Apply a thumb or correction and return the resulting note."""
        state = request.app.state
        await own_note(request, body.note_id)
        correction = (body.correction or "").strip()
        if body.kind == FEEDBACK_TYPE_CORRECTION and not correction:
            raise HTTPException(422, "A correction needs its new text")
        statements = await state.api.count_statements(state.peer_id)
        result = await state.api.record_feedback(
            state.peer_id, state.session_id, [body.note_id], body.kind,
            correction_text=correction or None, query=body.query,
        )
        if await state.api.count_statements(state.peer_id) < statements:
            state.dreams.start_soon(lambda: state.settings.nightly)
        if isinstance(result, Note):
            return _note_json(result)
        return _note_json(await state.api.get_note(body.note_id))

    @router.post("/settle")
    async def settle(request: Request, body: SettleRequest) -> dict:
        """Record what an unclear word means, and return the memory as it reads now."""
        state = request.app.state
        await own_note(request, body.note_id)
        had_statements = await state.api.has_statements_on(body.note_id)
        try:
            note = await state.api.settle_word(
                state.peer_id, body.note_id, body.word, body.answer, body.place,
                settled_by="user",
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        # They fell, or are a limit that names all the meanings and waits for a better one.
        if had_statements:
            state.dreams.start_soon(lambda: state.settings.nightly)
        return _note_json(note)

    async def preview_json(state, target: ForgetTarget) -> dict:
        """Return a preview, with the conversation it could be widened to."""
        try:
            preview = await state.api.preview_forget(
                state.peer_id, note_id=target.note_id, session_id=target.session_id
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(422, str(exc))
        note = target.note_id and await state.api.get_note(target.note_id)
        session = await state.api.get_session(note.session_id) if note and note.session_id else None
        # The app's own conversations are hours of unrelated notes, with nothing to name them.
        return preview.model_dump() | {"conversation": session and session.source and {
            "session_id": session.id, "title": session.metadata.get("title"),
        }}

    @router.post("/forget/preview")
    async def preview_forget(request: Request, body: ForgetTarget) -> dict:
        """List what forgetting would erase. Changes nothing."""
        return await preview_json(request.app.state, body)

    @router.post("/forget")
    async def forget(request: Request, body: ForgetRequest) -> dict:
        """Erase what the preview listed, or answer with a new preview if that has changed."""
        state = request.app.state
        preview = await preview_json(state, body)
        if preview["confirm_code"] != body.confirm_code:
            return {"changed": preview}
        try:
            report = await state.api.forget(
                state.peer_id, note_id=body.note_id, session_id=body.session_id,
                confirm_code=body.confirm_code,
            )
        except ValueError:  # it changed just now
            return {"changed": await preview_json(state, body)}
        if body.session_id == state.session_id:
            state.session_id = (await state.api.start_session(state.peer_id)).id
        state.dreams.reload()
        if report.conclusion_ids:
            state.dreams.start_soon(lambda: state.settings.nightly)
        return {"report": report.model_dump()}

    async def settings_json(state) -> dict:
        """Describe the settings without the keys themselves."""
        settings: LLMSettings = state.settings
        jobs = {}
        for job in LLM_JOB_MODELS:
            choice, resolved = settings.jobs.get(job), settings.resolve(job)
            jobs[job] = {
                "choice": choice and choice.model_dump(),
                "using": resolved and {
                    "provider": resolved[0].name, "model": resolved[0].model,
                },
            }
        return {
            "keys": {name: settings.key_for(name) is not None for name in CHOOSABLE_PROVIDERS},
            "jobs": jobs,
            "nightly": settings.nightly,
            "extraction": {
                "paused": _pause_json(state.api.extraction_pause),
                "waiting": await state.api.count_waiting_messages(),
            },
            "dream": {"running": state.dreams.running, "last": state.dreams.last},
        }

    async def apply(state, settings: LLMSettings) -> dict:
        """Save new settings, switch to them, and retry what failed under the old ones."""
        settings.save(settings_path)
        state.settings = settings
        state.api.configure_llms(settings)
        await state.api.requeue_failed_messages()
        return await settings_json(state)

    async def try_model(job: str, provider_name: str, key: str, model: str | None = None) -> None:
        """Make one small real call, or answer 422 with the reason it failed."""
        try:
            await check_model(provider_for_job(job, provider_name, model), key)
        except DeriverAPIError as exc:
            if exc.status in (401, 403):
                raise HTTPException(422, f"{provider_name.title()} didn't accept that key. ({exc})")
            raise HTTPException(422, f"Nothing was changed, because a test call failed. {exc}")
        except DeriverError:
            raise HTTPException(
                422, "Nothing was changed: the model answered, but not in the format Mnemosyne needs."
            )

    @router.get("/settings")
    async def get_settings(request: Request) -> dict:
        """Return which keys are set, the model per job, and the Dreamer's last run."""
        return await settings_json(request.app.state)

    @router.post("/settings/key")
    async def set_key(request: Request, body: KeyRequest) -> dict:
        """Try a provider's API key and save it, or remove the saved one."""
        key = None if body.key is None else _clean_key(body.key)
        if key:
            await try_model(LLM_JOB_SCORE, body.provider, key)
        settings = request.app.state.settings.model_copy(deep=True)
        if key:
            settings.keys[body.provider] = key
        else:
            settings.keys.pop(body.provider, None)
        return await apply(request.app.state, settings)

    @router.post("/settings/job")
    async def set_job(request: Request, body: JobRequest) -> dict:
        """Try a model for one job and switch to it, or go back to the automatic pick."""
        state = request.app.state
        if body.provider and body.model:
            key = state.settings.key_for(body.provider)
            if key is None:
                raise HTTPException(422, f"Add your {body.provider.title()} key first")
            await try_model(body.job, body.provider, key, body.model)
        settings = state.settings.model_copy(deep=True)
        if body.provider and body.model:
            settings.jobs[body.job] = JobChoice(provider=body.provider, model=body.model)
        else:
            settings.jobs.pop(body.job, None)
        return await apply(state, settings)

    @router.post("/settings/nightly")
    async def set_nightly(request: Request, body: NightlyRequest) -> dict:
        """Turn the daily Dreamer run on or off."""
        state = request.app.state
        state.settings = state.settings.model_copy(update={"nightly": body.on})
        state.settings.save(settings_path)
        return await settings_json(state)

    @router.get("/settings/models")
    async def models(request: Request) -> dict:
        """List the models of every provider that has a key; None if a list failed."""
        settings = request.app.state.settings

        async def fetch(name: str, key: str) -> tuple[str, list[dict] | None]:
            """Fetch one provider's list."""
            try:
                return name, await list_models(provider_for_job(LLM_JOB_SCORE, name), key)
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("Could not list the models of %s: %s", name, exc)
                return name, None

        return dict(await asyncio.gather(*(
            fetch(name, key) for name in CHOOSABLE_PROVIDERS if (key := settings.key_for(name))
        )))

    @router.post("/dream", status_code=202)
    async def dream(request: Request) -> dict:
        """Start a Dreamer run now."""
        state = request.app.state
        if not state.api.can_dream:
            raise HTTPException(422, "Add an API key first")
        state.dreams.start()
        return await settings_json(state)

    app.include_router(router)
    return app
