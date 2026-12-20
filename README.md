# DevCrew: a supervisor-led multi-agent coding team on LangGraph (Homework 4)

Give DevCrew a small programming task. A **supervisor** sits at the centre of a LangGraph `StateGraph` and after
every step decides who works next. Around it, **coder ∥ tester** and **reviewer ∥ static checker** run as parallel
branches. Two nodes aren't LLMs at all: the test run and the static checks are plain code, so "it works" never rests on
a model's word. A **human gate** (`interrupt()`) decides before anything is published.

## Architecture: hub-and-spoke with parallel branches

```
                              task
                                │
                         ┌──────▼──────┐
                         │   planner   │  files · signatures · acceptance criteria
                         └──┬───────┬──┘
                fan-out     │       │     (parallel)
                    ┌───────▼─┐   ┌─▼───────┐
          ┌────────►│  coder  │   │ tester  │◄────────┐
          │         └───────┬─┘   └─┬───────┘         │
          │       fan-in    │       │                 │
          │              ╔══▼═══════▼══╗              │
          │              ║  run_tests  ║  unittest, no LLM
          │              ╚══════╤══════╝              │
          │                     │                     │
          │ fix_code     ┌──────▼──────┐   fix_tests  │
          ├──────────────┤ SUPERVISOR  ├──────────────┘
          │              │ rules → LLM │
          │              │  → guards   │
          │              └─┬──▲───▲──┬─┘
          │       review   │  │   │  │  human
          │      ┌─────────┘  │   │  └───────────┐
          │      │ (parallel) │   │              │
          │  ┌───▼──────┐  ╔══╧═══╧═══════╗  ┌───▼────────┐
          │  │ reviewer │  ║ static_checks║  │ human gate │ interrupt()
          │  └──────────┘  ║  ast, no LLM ║  └─┬────┬───┬─┘
          │                ╚══════════════╝    │    │   │
          │   revise + note                    │    │   │ reject
          └────────────────────────────────────┘    │   ▼
                                           approve  │  END
                                              ┌─────▼─────┐
                                              │  publish  │──► END
                                              └───────────┘

   ┌─┐ LLM agent    ╔═╗ plain code    reviewer and static_checks both return to the supervisor
```

Double-line boxes are deterministic code. Two arrows into one node in the same step (coder + tester → run_tests,
reviewer + static_checks → supervisor) are LangGraph fan-ins: the node runs once, after both branches finish.

### How the supervisor decides

The supervisor first applies **rules**. Only the judgment calls go to the supervisor LLM, and its answer is then checked
against **hard guards**:

| Situation | Decided by | Next |
|---|---|---|
| tests pass, not yet reviewed | rule | review (reviewer ∥ static checks) |
| review `APPROVE` and static checks clean | rule | human gate |
| fix rounds used up (`--max-rounds`) | rule | human gate |
| tests fail | LLM | `fix_code` (the code breaks the plan) or `fix_tests` (a test contradicts the plan), with exact instructions |
| review `CHANGES` or static-check findings | LLM | `fix_code` with the issues worth a round, or `human` if only nits are left |
| LLM says `human` while tests fail and rounds remain | guard | overridden to `fix_code` |

Every decision lands in the trace with `by: rule`, `by: llm` or `by: llm, overridden ...`.

### Shared state (`devcrew/state.py`)

| Field | Written by | Read by |
|---|---|---|
| `task`, `max_rounds`, `workspace` | CLI | all |
| `plan` | planner | everyone (the contract the coder and tester build against independently) |
| `test_passed`, `test_output`, `phase="tested"` | run_tests | supervisor, workers, human gate |
| `review`, `phase="reviewed"` | reviewer | supervisor, human gate, publish |
| `checks` | static_checks | supervisor, human gate, publish |
| `next`, `rounds` | supervisor | router, guards |
| `coder_feedback` / `tester_feedback` | supervisor, human gate | coder / tester (cleared after use) |
| `approval`, `published_path` | human gate, publish | router, CLI |
| `history` | every node (append-only reducer, safe for parallel writes) | CLI, `result.json` |

The code lives in the workspace folder, not in the state. Every agent reads the current files from there.

### Other details

- **Independent tests.** On the first pass the tester runs in parallel with the coder and never sees the code, only
  the plan, so the tests check the spec rather than whatever the code happens to do.
- **Structured output everywhere.** Each LLM node returns a Pydantic object (`Plan`, `CodeResult`, `TestSuite`,
  `Review`, `Decision`). An answer that doesn't parse gets one retry with the error.
- **Roles enforced in code.** The coder can't write `test_*.py`, and the tester can't write anything else. Paths
  outside the workspace are rejected.
- **Static checks.** These run on `ast` with no LLM: syntax errors, planned files and functions missing, risky calls (`eval`,
  `exec`, `os.system`, `rmtree` ...) and risky imports (`subprocess`, `socket`, `pickle` ...).
- **Human in the loop.** `interrupt()` + `InMemorySaver` pause the graph. The CLI shows files, tests, review and
  checks, then resumes with `Command(resume=...)`. A `revise` sends the note to the coder.
- **Observability.** The local trace (`history` in `result.json`) has one event per node with seconds and tokens and
  who made each routing decision. With `LANGSMITH_TRACING=true` every node and LLM call also goes to LangSmith.

## Why LangGraph (vs. n8n)

1. **A dynamic hub with parallel branches.** The supervisor picks the next node at runtime from the state, and
   fan-out/fan-in (two branches, then a join) is just two edges in and out. In n8n that means Switch + Merge nodes
   and passing JSON between them by hand.
2. **`interrupt()` with a checkpointer** gives a real pause-and-resume human gate in a few lines.
3. Two nodes (`run_tests`, `static_checks`) are **not LLMs**. In code they're ordinary functions next to the agents.
4. **Tests in Git.** The whole graph, every loop and every human decision is covered by offline `pytest` tests with
   scripted fake models. An exported n8n workflow can't be unit-tested like that.

## Models per role

`devcrew/llm.py` picks a model per role from two tiers. `MODEL_<ROLE>` overrides one role, `LLM_MODEL` all of them.

| Role | Tier | Why |
|---|---|---|
| Planner | strong | everything downstream depends on exact names and testable criteria |
| Coder | strong | writes and repairs the code; the hardest job |
| Tester | fast | test writing from a precise plan is mostly mechanical; the test *run* is done in code |
| Reviewer | strong | must find problems the tests missed without inventing nits |
| Supervisor | fast | only judgment calls reach it (rules handle the rest), and its answer is guarded in code |

| `LLM_PROVIDER` | strong / fast default | Key |
|---|---|---|
| `local` (default) | whatever the llama.cpp server loaded | none |
| `ollama` | `qwen3:8b` | none |
| `groq` | `openai/gpt-oss-120b` / `openai/gpt-oss-20b` | `GROQ_API_KEY` |
| `openai` | `gpt-5` / `gpt-5-mini` | `OPENAI_API_KEY` |
| `anthropic` | `claude-opus-5-5` / `claude-sonnet-5-5` | `ANTHROPIC_API_KEY` |

**The example runs below used a local model with no API key at all:** Qwen3.8-27B (Unsloth `UD-Q4_K_XL` GGUF) on
the `llama-server` that ships with Unsloth, on an RTX 5090 Laptop GPU (24 GB):

```bash
~/.unsloth/llama.cpp/llama-server -m Qwen3.8-27B-UD-Q4_K_XL.gguf --jinja -ngl 99 -c 32768 -np 1 --port 8091
```

## Setup & usage

```bash
git clone https://github.com/AlexandrFedorciv/homework4.git && cd homework4
python3 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                       # pick a provider; local needs no key
pytest -v                                                  # offline, no model needed

python -m devcrew "write roman.py with to_roman(n) and from_roman(s) for 1..3999 ..."
#   --provider local|ollama|groq|openai|anthropic
#   --max-rounds 3        coder fix rounds before the human decides
#   --auto-approve        approve at the human gate without asking
#   --output-dir output
```

Each run writes `output/<timestamp>/workspace/` (the code and tests), `output/<timestamp>/result.json`
(status, test result, review, the full node-by-node trace) and, if approved, `output/published/<name>/` with `REPORT.md`.

## Project structure

```text
homework4/
├── prompts/              # one Markdown system prompt per LLM agent (5)
├── devcrew/
│   ├── state.py          # CrewState: the shared TypedDict
│   ├── models.py         # Pydantic schemas for structured output
│   ├── workspace.py      # path-checked file writes + the unittest runner
│   ├── llm.py            # role -> provider/model factory
│   ├── graph.py          # nodes, supervisor (rules + LLM + guards), static checks, wiring
│   └── cli.py            # streaming CLI, human gate prompt, result.json
├── tests/test_graph.py   # graph tests with scripted fake models
└── examples/             # a real run: published code, report, trace
```

## Tests

`pytest -v` runs the real compiled graph and real `unittest` runs, with scripted fake models (7 tests):
- **The full path.** Planner retry after an unparseable answer, coder ∥ tester in parallel, failing tests, the
  supervisor's fix, reviewer ∥ static checks in parallel, a `CHANGES` review, a fix, a human `revise`, approve, publish.
  It checks the exact node order and that every instruction reached the coder.
- **A wrong test.** The supervisor sends the tester back to fix a test that contradicts the plan.
- **Guard.** The supervisor LLM tries to send failing code to the human and is overridden.
- **Out of rounds.** The run goes to the human gate, and a reject publishes nothing.
- **Path and role checks.** `../evil.py` and a coder-written test file are both rejected.
- **Static checks.** Clean code, risky import and call, a missing function, a missing file, a syntax error.
- **No tests.** A workspace with no tests counts as failing.

## Example run and retrospective

See [examples/](examples/).

## Limitations

- `run_tests` runs model-written code on your machine with only a 60 s timeout. Use a container for untrusted tasks.
- Parallel branches only overlap if the model server takes concurrent requests (the local `llama-server -np 1` runs them one after another). Python + `unittest` only.
- The checkpointer is in memory, so a paused run can't be resumed after the process exits.
