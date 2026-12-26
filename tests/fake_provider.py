"""A local HTTP server that answers like Inworld and Tinker, for tests."""

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from mnemosyne.llm import catalog, providers

GOOD_KEYS = {"Basic inworld-good", "Bearer tinker-good"}


@dataclass
class FakeProvider:
    """What the server was asked, and which models it refuses."""

    requests: list[dict] = field(default_factory=list)
    broken_models: set[str] = field(default_factory=set)

    def models_used(self, system_prompt_start: str) -> list[str]:
        """Return the models that got requests whose system prompt starts like this."""
        return [
            r["model"] for r in self.requests
            if r["messages"][0]["content"].startswith(system_prompt_start)
        ]


def _answer(body: dict) -> dict:
    """Return the JSON a cooperative model would write for one of our prompts."""
    system, user = body["messages"][0]["content"], body["messages"][-1]["content"]
    if system.startswith("You extract"):
        text = user.split("<user_message>\n")[-1].split("\n</user_message>")[0]
        return {"notes": [{"quote": part} for part in text.split(" and ")]}
    if system.startswith("You score"):
        return {"labels": [{"n": n["n"], "durability": "permanent"} for n in json.loads(user)]}
    if system.startswith("You turn"):
        return {"statements": [
            {"kind": "fact", "content": f"The user said: {n['words']}", "about": "user",
             "section": "limits", "evidence": [{"n": n["n"], "quote": n["words"]}]}
            for n in json.loads(user)["notes"] if n["new"]
        ]}
    if system.startswith("You check"):
        return {"verdicts": [
            {"n": s["n"], "about": "user", "meant": True, "over": False, "adds": None,
             "verdict": "supported"}
            for s in json.loads(user)["statements"]
        ]}
    return {"ok": True, "links": []}


@contextmanager
def fake_provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeProvider]:
    """Serve both providers locally and point the app's provider table at them."""
    fake = FakeProvider()

    class _Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, payload: object) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/tinker.json":
                self._reply(200, [{"tinker_id": "org/T-1:serving", "input": "$0.12", "output": "$0.96"}])
            elif self.headers["Authorization"] not in GOOD_KEYS:
                self._reply(401, {"error": {"message": "bad key"}})
            else:
                self._reply(200, {"data": [
                    {"id": "lab/zeta", "pricing": {"prompt": "0.0000003", "completion": "0.0000012"}},
                    {"id": "lab/alpha"},
                    {"id": "lab/painter", "architecture": {"output_modalities": ["image"]}},
                ]})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            auth = self.headers["Authorization"]
            if auth not in GOOD_KEYS:
                key = auth.split(" ", 1)[1]
                self._reply(401, {"error": {"message": f"invalid key {key}"}})
            elif body["model"] in fake.broken_models:
                self._reply(400, {"error": {"message": "no such model"}})
            else:
                fake.requests.append(body)
                content = json.dumps(_answer(body))
                self._reply(200, {"choices": [{"message": {"content": content}}]})

        def log_message(self, *_: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    for name in ("inworld", "tinker"):
        monkeypatch.setitem(
            providers.PROVIDERS, name, replace(providers.PROVIDERS[name], base_url=base)
        )
    monkeypatch.setattr(catalog, "TINKER_MODELS_URL", f"{base}/tinker.json")
    try:
        yield fake
    finally:
        server.shutdown()
        server.server_close()
