"""DevCrew: a multi-agent system with an orchestrator.

The orchestrator turns a programming task into delegations to three specialist agents
(coder, tester, reviewer), reads their reports, sends failures back for fixing and finishes
only when the tests really pass (checked in code, not taken from the model).

Usage: python crew.py "write a function that ..." [--provider anthropic|groq|openai|ollama|local] [--max-steps 25]
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from llm import LLMError, make_chat

ROOT = Path(__file__).parent


class ToolError(Exception):
    pass


class Trace:
    """Every event of every agent goes to one log file, tagged with the agent's name."""
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, who, kind, data):
        text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
        line = f"[{datetime.now():%H:%M:%S}] {who:<12} {kind:<7} {text}"
        print(line if len(line) < 400 else line[:400] + " ...")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


class Workspace:
    """The shared folder the agents work in. Paths are checked so no agent can write outside it."""
    def __init__(self, root):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.last_test = (False, "tests never ran")

    def _path(self, name):
        p = (self.root / name).resolve()
        if not p.is_relative_to(self.root) or p.suffix != ".py":
            raise ToolError(f"'{name}' rejected: only .py files inside the workspace are allowed.")
        return p

    def list_files(self):
        return ", ".join(sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*.py"))) or "(empty)"

    def read_file(self, path):
        p = self._path(path)
        if not p.exists():
            raise ToolError(f"{path} does not exist. Files: {self.list_files()}")
        return p.read_text(encoding="utf-8")

    def write_file(self, path, content, tests):
        if Path(path).name.startswith("test_") != tests:
            raise ToolError("The coder writes only solution files, the tester only test_*.py files.")
        p = self._path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"wrote {path} ({len(content.splitlines())} lines)"

    def run_tests(self):
        # -B: no .pyc cache, a same-size rewrite within one second would otherwise run stale bytecode.
        # shortcut: runs model-written code with only a timeout, no sandbox; use a container for untrusted tasks.
        try:
            r = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", ".", "-p", "test_*.py", "-v"],
                               cwd=self.root, capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            self.last_test = (False, "timeout")
            raise ToolError("Tests did not finish within 60 s (endless loop?).")
        out = (r.stdout + r.stderr)[-4000:]
        self.last_test = (r.returncode == 0 and "Ran 0 tests" not in out, out)
        return f"exit code {r.returncode}, passed={self.last_test[0]}\n{out}"


def tool(name, description, properties=None, required=(), fn=None):
    return {"name": name, "description": description, "fn": fn,
            "input_schema": {"type": "object", "properties": properties or {}, "required": list(required)}}


class Agent:
    """One LLM with its own system prompt and its own tools, running an explicit tool loop.
    The loop ends when the model calls its finish tool and the finish check (if any) accepts it."""
    def __init__(self, name, system, tools, finish, chat_factory, trace, max_steps=15, finish_check=None):
        self.name, self.trace, self.max_steps, self.finish_check = name, trace, max_steps, finish_check
        self.tools = {t["name"]: t for t in tools + [finish]}
        self.finish = finish["name"]
        self.chat = chat_factory(name, system, list(self.tools.values()))

    def run(self, task):
        self.trace.log(self.name, "task", task)
        send = {"user_text": task}
        for _ in range(self.max_steps):
            text, calls = self.chat.turn(**send)
            if text.strip():
                self.trace.log(self.name, "note", text.strip())
            if not calls:
                send = {"user_text": f"Use your tools. Call {self.finish} when you are done."}
                continue
            results = []
            for cid, name, args in calls:
                self.trace.log(self.name, "call", {"tool": name, "args": args})
                try:
                    if name not in self.tools:
                        raise ToolError(f"Unknown tool '{name}'. Tools: {', '.join(self.tools)}")
                    if not isinstance(args, dict):
                        raise ToolError("Arguments were not valid JSON.")
                    if name == self.finish:
                        if self.finish_check:
                            self.finish_check(args)
                        self.trace.log(self.name, "finish", args)
                        return args
                    out, err = str(self.tools[name]["fn"](**args)), False
                except (ToolError, TypeError) as e:  # TypeError = missing/extra arguments from the model
                    out, err = f"ERROR: {e}", True
                self.trace.log(self.name, "error" if err else "result", out)
                results.append((cid, out, err))
            send = {"results": results}
        self.trace.log(self.name, "limit", f"stopped after {self.max_steps} steps")
        return {"status": "failed", "report": f"{self.name} hit the step limit without finishing."}


CODER = """You are the CODER in a small dev team. You get one task from the orchestrator.
Write clean, working Python solution files (never test_*.py) with write_file. If you are fixing a bug,
read the files and the test output first. You may run_tests to check yourself.
Finish with finish(report): which files you wrote and what they do, in 2-4 lines."""

TESTER = """You are the TESTER in a small dev team. Write unittest tests in test_*.py files that check the
specification you are given, including edge cases and invalid input. Read the solution files to know
the module and function names. Then run_tests. Do NOT change tests just to make broken code pass.
Finish with finish(report): how many tests, which pass, and for each failure the exact cause."""

REVIEWER = """You are the REVIEWER in a small dev team. Read all files and review them for correctness,
missed edge cases, clarity and safety. You cannot change files.
Finish with finish(report): verdict APPROVE or CHANGES, then a short list of concrete issues (max 5)."""

ORCHESTRATOR = """You are the ORCHESTRATOR of a dev team. You never write code yourself; you delegate.
Workers (each starts fresh, so give every task full context: the spec, file names, earlier failures):
- coder: writes and fixes solution files
- tester: writes test_*.py from the spec and runs them
- reviewer: reads the code and reports issues

Process:
1. Make a short plan, then delegate the implementation to the coder.
2. Delegate tests to the tester (give it the spec, not the coder's code).
3. If tests fail, decide if the code or the test is wrong and send the exact failure to that worker. Repeat.
4. When tests pass, delegate a review. Send only real CHANGES issues back to the coder, then re-test.
5. final_answer(status="done", summary) once tests pass. It runs the tests itself and refuses if they fail.
   Use status="failed" with the reason if the task cannot be done, or "clarification" with a question
   if the task is too unclear to start."""


def build_crew(chat_factory, trace, workspace, max_steps=25):
    ws, stats = workspace, {"delegations": []}
    files = [tool("list_files", "List the .py files in the workspace.", fn=ws.list_files),
             tool("read_file", "Read a file.", {"path": {"type": "string"}}, ["path"], fn=ws.read_file)]
    run_tests = tool("run_tests", "Run all test_*.py with unittest and return the output.", fn=ws.run_tests)

    def writer(tests):
        return tool("write_file", "Create or overwrite a .py file.", {"path": {"type": "string"}, "content": {"type": "string"}},
                    ["path", "content"], fn=lambda path, content: ws.write_file(path, content, tests))

    report = tool("finish", "Hand your report back to the orchestrator.", {"report": {"type": "string"}}, ["report"])
    workers = {
        "coder": (CODER, files + [writer(False), run_tests]),
        "tester": (TESTER, files + [writer(True), run_tests]),
        "reviewer": (REVIEWER, files),
    }

    def delegate(agent, task):
        if agent not in workers:
            raise ToolError(f"Unknown agent '{agent}'. Use one of: {', '.join(workers)}")
        system, tools = workers[agent]
        result = Agent(agent, system, tools, report, chat_factory, trace).run(task)
        stats["delegations"].append(agent)
        return f"[{agent} report]\n{result.get('report', '')}\nWorkspace files: {ws.list_files()}"

    def check_final(args):
        if args.get("status") == "done":
            ws.run_tests()  # verify ourselves, the model's word is not enough
            if not ws.last_test[0]:
                raise ToolError("Tests do not pass, so the task is not done:\n" + ws.last_test[1][-1500:])

    final = tool("final_answer", "End the whole run.", {
        "status": {"type": "string", "enum": ["done", "failed", "clarification"]},
        "summary": {"type": "string"}, "question": {"type": "string"}}, ["status"])
    orch = Agent("orchestrator", ORCHESTRATOR, [tool("delegate", "Give one task to one worker agent and get its report.", {
        "agent": {"type": "string", "enum": list(workers)}, "task": {"type": "string"}}, ["agent", "task"], fn=delegate)],
        final, chat_factory, trace, max_steps, check_final)
    return orch, stats


def run(task, chat_factory, run_dir, max_steps=25):
    trace = Trace(run_dir / "trace.log")
    ws = Workspace(run_dir / "workspace")
    orch, stats = build_crew(chat_factory, trace, ws, max_steps)
    try:
        answer = orch.run(task)
    except LLMError as e:
        trace.log("system", "error", str(e))
        answer = {"status": "failed", "summary": f"LLM error: {e}"}
    if answer["status"] != "done":  # only "done" is re-verified at finish; record the real state for the rest
        ws.last_test = (False, ws.last_test[1])
    result = {"task": task, "status": answer["status"], "summary": answer.get("summary") or answer.get("report", ""),
              "question": answer.get("question"), "tests_passed": ws.last_test[0], "files": ws.list_files(),
              "delegations": stats["delegations"], "workspace": str(ws.root)}
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    trace.log("system", "result", result)
    return result


def main():
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task")
    ap.add_argument("--provider", default=os.getenv("LLM_PROVIDER", "anthropic"))
    ap.add_argument("--max-steps", type=int, default=25)
    a = ap.parse_args()
    run_dir = ROOT / "output" / datetime.now().strftime("%Y%m%d-%H%M%S")
    try:
        result = run(a.task, lambda name, system, tools: make_chat(a.provider, system, tools), run_dir, a.max_steps)
    except LLMError as e:
        sys.exit(f"LLM setup error: {e}")
    print(f"\nStatus: {result['status']}  tests passed: {result['tests_passed']}\n{result['summary']}\nOutput: {run_dir}")


if __name__ == "__main__":
    main()
