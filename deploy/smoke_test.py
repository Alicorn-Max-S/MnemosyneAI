"""Exercise a running Mnemosyne container with its real models.

Usage: smoke_test.py <base url> <token>
"""

import json
import sys
import time
import urllib.request

BASE, TOKEN = sys.argv[1:]


def call(path: str, body: dict | None = None) -> dict | list:
    """Send one API request and return its JSON."""
    request = urllib.request.Request(
        BASE + "/api" + path,
        data=json.dumps(body).encode() if body else None,
        headers={"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def remember(text: str) -> dict:
    """Save one memory and wait for the pipeline to finish."""
    message_id = call("/remember", {"text": text})["message_id"]
    for _ in range(120):
        out = call(f"/remember/{message_id}")
        if out["status"] in ("completed", "dead_letter"):
            assert out["status"] == "completed" and out["notes"], out
            return out["notes"][0]
        time.sleep(0.5)
    raise AssertionError(f"timed out saving {text!r}")


for fact in (
    "My golden retriever Buddy loves swimming in the lake",
    "I have a severe allergy to shellfish",
    "I work as a carpenter in Portland",
):
    remember(fact)
old = remember("My sister Ana lives in Boston")

# Checks that every stage works, not how good the ranking is: these are questions
# the models get right. They share no telling word with the memory to be found.
for question, expected in (
    ("what does my dog like to do?", "Buddy"),
    ("what food should a restaurant avoid serving me?", "shellfish"),
    ("what is my job?", "carpenter"),
):
    out = call("/recall", {"query": question})
    top = out["results"][0]
    print(f"{question} -> {top['note']['content']} "
          f"(colbert {top['scores']['colbert_score']}, {out['latency_ms']:.0f} ms)")
    assert expected in top["note"]["content"], out
    assert top["scores"]["colbert_score"], "the ColBERT reranker did not run"

call("/feedback", {"note_id": old["id"], "kind": "correction",
                   "correction": "My sister Ana lives in Denver"})
found = [r["note"]["content"] for r in call("/recall", {"query": "where does Ana live?"})["results"]]
assert "Denver" in found[0] and not any("Boston" in text for text in found), found
print("correction ok")
