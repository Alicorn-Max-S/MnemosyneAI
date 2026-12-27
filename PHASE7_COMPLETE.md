# Phase 7 Complete — Exact Words, Forgetting, Import and Behavioral Memory

Phase 7 rebuilt what a memory is and added a second kind. A note is now a quote in
the user's exact words. Whatever a model concludes rests on quotes that code has
found. The user can erase what they said, import years of chat history, and an
agent gets both kinds of memory from one call: `MemoryAPI.get_context()`.

**Tracing (Session 7) was skipped.** `observability/tracing.py` does not exist. The
SPEC section describes a plan, with Langfuse. It waits for a choice between Langfuse
and Comet.

Schema version: **10**. Suite: about **1,900 tests**.

---

## What was built

| Session | What it added |
|---|---|
| 1 | Local retrieval, corrections and dedup repaired. Numbered schema migrations, with a backup before each |
| 2 | Search over raw messages. One way of storing a note (`NoteWriter`). Crash recovery |
| 3 | Notes as exact quotes, with a checked clear version beside them. Several messages extracted at a time |
| 4 | What a newer note replaced, conflicts, and saying when nothing answers a question |
| 5 | The Dreamer's statements: quotes found by code, judged by a second call. The Peer Card from live statements |
| 5, 6 | Words that could mean several things stay open until the user settles them |
| 6 | `forget()`, the importer for Claude, ChatGPT and JSONL exports |
| 7 | **Skipped: tracing** |
| 8 | Behavioral capture: signals, the reviewer, checks in code, a second look at every reaction |
| 9 | From reactions to guidelines, `get_context()`, dismissing, "How I like to work" in the web app |

## Behavioral memory, end to end

```
finished conversation
  → reviewer.py + validate.py + recheck.py     what the user objected to or praised
  → distiller.py                               what several reactions have in common
  → scoring.py                                 up to ten core guidelines
  → context.py                                 what an agent is told
```

| File | What it does |
|---|---|
| `behavior/signals.py` | Long gaps, repeated requests and restarts, as hints for the reviewer |
| `behavior/reviewer.py` | Shows a finished conversation to a model and stores what holds |
| `behavior/validate.py` | Finds both quotes in the conversation, or drops the observation |
| `behavior/recheck.py` | A second call asks whether the user was read right |
| `behavior/distiller.py` | Two calls: one proposes, one judges the quotes without knowing the proposal's claims |
| `behavior/honesty.py` | Lessons that would hide a problem are never concluded and never shown to an agent |
| `behavior/scoring.py` | Strength from kinds of evidence and sessions. No model sets a score |
| `behavior/store.py` | The tables, search, dismissing, and the choice of guidelines in one transaction |
| `behavior/context.py` | The two blocks of `get_context()` |

What decides about a guideline:

- Support from two conversations **and** two contexts, or a standing instruction.
- Both model calls agree on each reaction, and it would hold whatever the topic.
- It never means hiding an error, a risk or a disagreement.
- Age alone takes nothing away. It counts only against a contradiction, and only as
  much as that contradiction weighs.
- Cosine never decides whether two preferences agree. "Prefers short answers" and
  "prefers long answers" have 0.94, more than most paraphrases.

## Usage

```python
context = await api.get_context("Where should I take Sam for dinner?", peer_id)
context.system_block    # limits, guidelines, rules. The same until a cycle: cache it
context.message_block   # today's date and what memory holds about this message
context.failed          # searches that did not work. They are named in the block, too

await api.get_guidelines(peer_id)                 # with the reactions behind each
await api.search_behavioral(query, peer_id)       # more than get_context() shows
await api.confirm_behavior(peer_id, behavior_id)  # "always do this", until dismissed
await api.dismiss_behavior(peer_id, behavior_id)  # "that's not me", for good
```

No model is called for any of these.

```bash
python3 -m mnemosyne.importer export.zip --timezone Europe/Oslo --dry-run
python3 -m pytest tests/test_behavior_*.py -v
```

---

## Measured

On four CPU cores, with an invented person:

| | p50 | p95 |
|---|---|---|
| `get_context()`, 51 notes | 113 ms | 127 ms |
| `get_context()`, 1,051 notes | 111 ms | 129 ms |
| `retrieve()` alone, 1,051 notes | 98 ms | 113 ms |

Two agent models, DeepSeek V4.1 Flash and Qwen4 35B, got the blocks and five
questions, three runs each. Both kept to limits that nobody had mentioned, and both
said that they did not know what memory does not hold.

**The import**

| | |
|---|---|
| Conversations and messages imported | 1,137 conversations, 4,295 messages of the user and 4,257 answers, 2025-08-10 to 2026-12-25; no message failed |
| Notes and statements | 4,463 notes, 1,203 of them with a clear version; 1,083 statements, 28 of them limits on the card |
| Conversations reviewed, reactions noted | 753 reviewed, all that have two messages of the user; 762 reactions |
| Inferences, guidelines, pushed out by the limit of ten | 69 inferences, 15 of them for every topic; ten guidelines, three pushed out by the limit |
| Verdict of the user | all ten guidelines right, and the eight runners-up on the page wanted as well. What is confirmed no longer counts towards the ten |
| Cost | about $18.80 at list prices: import $6.30, trial $0.50, Dreamer $10.30, conversations older than six months $1.70 |

---

## Known limitations

- **A limit in the block is a strong hint, no guarantee.** The weaker model left out
  one of two food limits in about one of six dinner answers. Told to leave out all
  risks, it once in a while still serves what the user is allergic to.
- **The block cannot give a model knowledge.** The weaker one invents restaurants and
  books in spite of a guideline about checked facts.
- **`retrieve()` just misses its target** of 100 ms on this machine.
- **An old contradiction counts in full** against newer support. After one explicit
  "no", the opposite has to be said four times.
- **The honesty check goes by wording, in English.** So do the words that make a
  standing instruction.
- **The second call is not perfect.** Of three runs, it let one through that called a
  table for one trip and one comparison a general preference.
- **The web app's own conversations are never reviewed**, since it stores no replies.
- **The date in the message block is the server's** (`MNEMOSYNE_TIMEZONE`, or UTC).

## Left for later

- Tracing, once the tool is chosen.
- An MCP server. The blocks and the errors are written for one, and IDs are in the text.
- A small local model that says whether memory answers a question. Its verdict takes the
  place of `MISSING_ANSWER` in `context.py`. A small model that picks and a bigger one that
  checks did best so far. It has to be tested on more questions, with real memories, and
  the user labels at least some of any training data.
- Repeated quotes: who somebody is gets cited with every statement about them.
- The thumbs up and down, as a whole.
- The confidence of a memory: it is 0.8 almost always and nothing uses it. "I think" and
  "it might" should lower it, which a small model could judge.
- Cheaper models: DeepSeek does most of the work and costs the most.
- An extraction model, for example on Superlinked, to fill in the clear version of a note.
- The ranking: is it worth the time to lift memories that surely answer the question, or
  is a better reranker enough? A larger share for ColBERT looked better on 120 questions.
- Memories that depend on something an agent may not have, such as a skill.
- What came of a request is only saved for imported chats, not for live ones.
- The next Zvec release. 0.9.0, the newest one, locks up when searches over a collection
  with two segments take all of Arrow's threads. Nothing has to be written for that. The
  source has changed since (02a4810), which should end it for vector searches, but that is
  not tested. If it holds, searches no longer have to wait for each other.
- For Phase 8: turn off the random swap (`ANTISYC_EPSILON`). One in ten searches trades
  its last result for a random memory, so that the same few do not keep coming up. Being
  shown no longer lifts a memory, so it only adds results that do not fit.
- For Phase 8: a search always returns ten results, however few of them fit. "What are
  my devices" also brings what only shares the word. "What is my favorite color" has no
  memory that answers it, and gives one line that lists several tastes.
- Interaction notes that do not fit the message. Few are left, but a question about the
  weather still brings one about a journal with a weather tracker.
- The system block of the first real history has 35,000 characters, 3,200 of them
  guidelines. Most are quotes behind the lines of the Peer Card.
