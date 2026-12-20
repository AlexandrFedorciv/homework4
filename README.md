# DevCrew: a multi-agent system with orchestration

Give DevCrew a small programming task. An **orchestrator agent** plans it and delegates the work to three
**specialist agents** — a coder, a tester and a reviewer. It reads their reports, sends failures back to the right
agent and finishes only when the tests really pass. That last check is done in code, not taken from the model.

It's Homework 4 (multi-agent system with orchestration). It reuses the provider layer (`llm.py`) from Homework 3.

How a run is meant to go (an illustration, not a recorded run):

```
> python crew.py "write slugify(text) in slug.py: lowercase, ASCII only, words joined by '-', no leading/trailing '-'"

orchestrator  delegate  coder    -> wrote slug.py
orchestrator  delegate  tester   -> 7 tests, 1 fails: accents are dropped instead of transliterated ("é" -> "")
orchestrator  delegate  coder    -> fixed with unicodedata.normalize
orchestrator  delegate  tester   -> 7/7 pass
orchestrator  delegate  reviewer -> APPROVE
orchestrator  final_answer done  (tests re-run by code: pass)
```

## Architecture

```
                         ┌──────────────── orchestrator (LLM) ────────────────┐
  task ────────────────► │ tools: delegate(agent, task) · final_answer         │
                         │ plans, routes failures, decides when it is done     │
                         └──────┬───────────────┬───────────────┬──────────────┘
                     delegate   │               │               │   each worker = a fresh Agent:
                                ▼               ▼               ▼   own system prompt, own tools,
                          ┌─────────┐     ┌─────────┐     ┌──────────┐  own loop, ends with finish(report)
                          │  coder  │     │ tester  │     │ reviewer │
                          │ write   │     │ write   │     │ read     │
                          │ (no     │     │ (test_* │     │ only     │
                          │ tests)  │     │ only)   │     │          │
                          │ read    │     │ read    │     │          │
                          │ run     │     │ run     │     │          │
                          └────┬────┘     └────┬────┘     └────┬─────┘
                               └───────────────┴───────────────┘
                                   shared workspace (output/<run>/workspace)
                                   + one trace with every agent's events
```

| File | What it does |
|---|---|
| `crew.py` | `Agent` (one explicit tool loop, reused for every agent), `Workspace` (sandboxed file tools + `run_tests`), the four system prompts, the orchestrator's `delegate` tool, the final check, the CLI. |
| `llm.py` | One `turn()` interface for Anthropic (native SDK) and OpenAI-compatible providers (Groq, OpenAI, Ollama, llama.cpp). Same as Homework 3. |
| `test_crew.py` | Offline tests with a scripted fake model per agent. No key needed. |

### Orchestration

- **Orchestrator–worker pattern.** Only the orchestrator talks to the user's task. It calls `delegate(agent, task)`;
  that builds a worker `Agent`, runs its whole loop, and returns the worker's `finish(report)` as the tool result.
- **Fresh worker per delegation.** Workers keep no memory between tasks, so the orchestrator must put the full
  context (spec, file names, the exact failure) into each task. The shared workspace carries the state.
- **Separated roles, enforced in code.** The coder can't write `test_*.py`, the tester can only write `test_*.py`
  (so it can't "fix" the code to pass its own tests), the reviewer can only read.
- **Feedback loop.** Failing test output goes back to the orchestrator, which decides whether the code or the test
  is wrong and re-delegates. A review with `CHANGES` goes back to the coder, then the tests run again.
- **Verified finish.** `final_answer(status="done")` re-runs the tests itself and is refused while they fail.
- **Clean termination.** Every run ends with `done`, `failed` or `clarification`. Step limits (25 for the
  orchestrator, 15 per worker), LLM errors and tool errors end the run with a result instead of a crash.
- **Errors go back to the model.** Unknown agent/tool, bad JSON, a path outside the workspace, a test timeout:
  the agent gets `ERROR: ...` and can retry.

## Setup

Needs Python 3.10+.

```powershell
git clone https://github.com/AlexandrFedorciv/homework4.git
cd homework4
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # add a key for the provider you use
python test_crew.py         # offline, no key: "all tests passed"
```

Providers are the same as Homework 3: `--provider anthropic|groq|openai|ollama|local`
(`LLM_MODEL`, `LLM_BASE_URL`, `LLM_TIMEOUT` override the defaults).

## Usage

```powershell
python crew.py "<task>" [--provider anthropic|groq|openai|ollama|local] [--max-steps 25]
```

Example tasks:

```
write slugify(text) in slug.py: lowercase, ASCII only, words joined by '-', no leading/trailing '-'
write roman.py with to_roman(n) and from_roman(s) for 1..3999, raise ValueError outside the range
write a Stack class in stack.py with push, pop, peek, is_empty; pop on empty raises IndexError
make it fast                                     <- too vague: the orchestrator should answer with status clarification
```

Each run writes to `output/<timestamp>/`: `workspace/` (the code and tests the agents wrote),
`trace.log` (every task, tool call, result and report, tagged with the agent's name) and `result.json`
(`status`, `summary`, `tests_passed`, `files`, `delegations`).

## Tests

`python test_crew.py` drives the real orchestration with scripted models and checks:
a full coder → tester → coder (fix) → reviewer flow ending in `done`; an early `final_answer` refused because the tests
fail; an unknown agent; path traversal (`../evil.py`) blocked; the coder trying to write a test file; an unknown tool;
worker reports reaching the orchestrator; and the step limit ending cleanly with `failed`.

## Limitations

- `run_tests` executes model-written code on your machine with only a 60 s timeout. Use a container or VM for
  anything untrusted.
- Workers run one at a time (sequential delegation), not in parallel.
- Python + `unittest` only; files are limited to `.py`.
