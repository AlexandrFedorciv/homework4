# DevCrew: a multi-agent coding team orchestrated with LangGraph (Homework 4)

Give DevCrew a small programming task. Four agents (**planner, coder, tester, reviewer**) work on it as a
**LangGraph** `StateGraph` over one shared state. Failing tests go back to the coder, and so do review issues. A
coder that thinks a test is wrong can send it back to the tester. A **human-in-the-loop gate** decides before
anything is published. The tests are run by code, so "it works" never rests on a model's word.

## Architecture

```mermaid
flowchart TD
    START([task]) --> P["1. Planner<br/>files, signatures,<br/>acceptance criteria, edge cases"]
    P -->|plan| C["2. Coder<br/>writes solution files<br/>(never test_*.py)"]
    C -->|"no tests yet, or<br/>tests_wrong (budget left)"| T["3. Tester<br/>writes test_*.py from the plan"]
    C -->|code changed| R
    T --> R["4. run_tests (code, not an LLM)<br/>python -B -m unittest"]
    R -->|"fail & rounds < max<br/>(feedback = test output)"| C
    R -->|pass| V["5. Reviewer"]
    R -->|"fail & out of rounds"| H
    V -->|"CHANGES & rounds < max<br/>(feedback = issues)"| C
    V -->|"APPROVE (or out of rounds)"| H{"6. Human gate<br/>LangGraph interrupt()"}
    H -->|approve| PUB["7. Publish<br/>output/published/&lt;name&gt;/ + REPORT.md"]
    H -->|"revise (human feedback)"| C
    H -->|reject| END([END])
    PUB --> END
```

### Shared state (`devcrew/state.py`)

| Field | Written by | Read by | Purpose |
|---|---|---|---|
| `task`, `max_rounds`, `workspace` | CLI | all | input and the loop guard |
| `plan` | planner | coder, tester, reviewer, publish | files, signatures, acceptance criteria, edge cases (`Plan` schema) |
| `tests_written`, `tests_wrong` | tester / coder | router, tester | first test pass, and the coder's claim that a test contradicts the plan |
| `test_passed`, `test_output` | run_tests | router, coder, reviewer, human, publish | the real `unittest` result, computed in code |
| `feedback` | run_tests / reviewer / human gate | coder (then cleared) | the one thing the coder must fix next |
| `review` | reviewer | router, human gate, publish | `APPROVE` / `CHANGES` + issues (`Review` schema) |
| `rounds` | coder | router | fix rounds so far; at `max_rounds` the human decides |
| `approval`, `published_path` | human gate / publish | router, CLI | `approved` / `revise` / `rejected`, and where it was saved |
| `history` | every node (append-only reducer) | CLI, `result.json` | the local trace: one event per node, with time and tokens |

The code itself lives in the workspace folder, not in the state. Every agent reads the current files from there.

### Orchestration details

- **Explicit graph, bounded loops.** The routers in `graph.py` are plain functions over the state. Every loop
  goes through the coder, and every coder fix counts one round. Out of rounds means the human gate, never an
  endless loop. There is also a LangGraph `recursion_limit` as a hard backstop.
- **Structured output everywhere.** Each agent returns a Pydantic object (`Plan`, `CodeResult`, `TestSuite`,
  `Review`). An answer that doesn't match the schema gets one retry with the parse error shown to the model.
- **Roles enforced in code.** The coder can't write `test_*.py`, and the tester can't write anything else, so
  neither can "fix" the other's work to make the tests pass. Paths outside the workspace and non-`.py` files are rejected.
- **Human in the loop.** `interrupt()` + an `InMemorySaver` checkpointer pause the graph. The CLI shows the files,
  test result and review, then resumes with `Command(resume={"action": "approve" | "revise" | "reject"})`.
  A `revise` sends the human's note to the coder.
- **Observability.** A local trace (`history` in `result.json`) has one event per node with seconds and tokens.
  With `LANGSMITH_TRACING=true`, every node, LLM call and structured output also goes to LangSmith, because LangGraph
  and LangChain models trace themselves.

## Why LangGraph (vs. n8n)

1. The heart of it is a set of **cycles over a shared state** (tests ⇄ coder, review ⇄ coder, tester ⇄ coder,
   human ⇄ coder). `StateGraph` + conditional edges model that directly. n8n would need loop nodes and JSON plumbing.
2. **`interrupt()` with a checkpointer** gives a real pause-and-resume human gate in a few lines.
3. One node, `run_tests`, is **not an LLM** but a subprocess. In code it's an ordinary function.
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
├── prompts/              # one Markdown system prompt per agent
├── devcrew/
│   ├── state.py          # CrewState: the shared TypedDict
│   ├── models.py         # Pydantic schemas for structured output
│   ├── workspace.py      # path-checked file writes + the unittest runner
│   ├── llm.py            # role -> provider/model factory
│   ├── graph.py          # nodes, routers, StateGraph, interrupt()
│   └── cli.py            # streaming CLI, human gate prompt, result.json
├── tests/test_graph.py   # graph tests with scripted fake models
└── examples/             # a real run: published code, report, trace
```

## Tests

`pytest -v` runs the real compiled graph and real `unittest` runs, with scripted fake models (5 tests):
- **The full loop.** The planner's first answer doesn't parse and is retried. Tests fail, the coder fixes it, the
  reviewer asks for changes, the coder fixes them, the human asks for a revision, then approves and the result is
  published. The test checks the exact node order and that each piece of feedback reached the coder.
- **Out of rounds.** The run goes to the human gate, and a reject publishes nothing.
- **A wrong test.** The coder blames a test, the tester fixes it and the tests pass.
- **Path and role checks.** `../evil.py` and a coder-written test file are both rejected.
- **No tests.** A workspace with no tests counts as failing.

## Example run and retrospective

See [examples/](examples/).

## Limitations

- `run_tests` runs model-written code on your machine with only a 60 s timeout. Use a container for untrusted tasks.
- One agent at a time; Python + `unittest` only.
- The checkpointer is in memory, so a paused run can't be resumed after the process exits.
