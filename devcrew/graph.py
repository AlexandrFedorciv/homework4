"""The LangGraph StateGraph: a supervisor hub with parallel worker branches.

planner fans out to coder + tester in parallel -> run_tests -> supervisor.
The supervisor routes to: review (reviewer + static_checks in parallel, back to the supervisor),
fix_code (coder -> run_tests), fix_tests (tester -> run_tests), or the human gate (publish / revise / reject).
"""
import ast
import json
import re
import shutil
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .models import CodeResult, Decision, Plan, Review, TestSuite
from .state import CrewState
from .workspace import Workspace, WorkspaceError, dump

PROMPTS = Path(__file__).parent.parent / "prompts"
RISKY_CALLS = {"eval", "exec", "compile", "__import__", "system", "popen", "rmtree", "remove", "unlink", "rmdir"}
RISKY_MODULES = {"subprocess", "socket", "pickle", "ctypes", "shutil", "requests", "urllib"}


class AgentError(Exception):
    pass


def static_findings(files, plan):
    """Checks that need no LLM: syntax, planned files and functions exist, risky calls/imports."""
    findings, defined = [], set()
    for path in (f["path"] for f in plan["files"]):
        if path not in files:
            findings.append(f"planned file {path} is missing")
    for path, source in files.items():
        try:
            tree = ast.parse(source)
        except SyntaxError as e:
            findings.append(f"{path}:{e.lineno}: syntax error: {e.msg}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined.add(node.name)
            elif isinstance(node, ast.Call):
                name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
                if name in RISKY_CALLS:
                    findings.append(f"{path}:{node.lineno}: risky call {name}()")
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                findings += [f"{path}:{node.lineno}: risky import {m}" for m in modules if m.split(".")[0] in RISKY_MODULES]
    for signature in plan["functions"]:
        m = re.match(r"\s*(?:def\s+|class\s+)?([A-Za-z_][\w.]*)", signature)
        if m and m.group(1).split(".")[-1] not in defined:
            findings.append(f"planned '{m.group(1)}' is not defined")
    return findings


def build_graph(llm_for, publish_dir="output/published", checkpointer=None):
    """llm_for(role) returns a LangChain chat model (or a fake with .with_structured_output)."""

    def ask(role, schema, user):
        """One structured call; a parse failure is retried once with the error shown to the model."""
        system = (PROMPTS / f"{role}.md").read_text(encoding="utf-8")
        messages = [SystemMessage(system), HumanMessage(user)]
        runnable = llm_for(role).with_structured_output(schema, include_raw=True)
        for _ in range(2):
            start = time.time()
            out = runnable.invoke(messages)
            usage = getattr(out.get("raw"), "usage_metadata", None) or {}
            event = {"node": role, "seconds": round(time.time() - start, 1),
                     "tokens_in": usage.get("input_tokens"), "tokens_out": usage.get("output_tokens")}
            if out.get("parsed") is not None:
                return out["parsed"], event
            messages.append(HumanMessage(f"Your answer did not match the schema: {out.get('parsing_error')}. Answer again."))
        raise AgentError(f"{role} returned no valid {schema.__name__} after 2 attempts")

    def write_files(state, files, tests):
        ws, errors = Workspace(state["workspace"]), []
        for f in files:
            try:
                ws.write(f.path, f.content, tests)
            except WorkspaceError as e:
                errors.append(str(e))
        return errors

    def brief(state):
        return f"Task:\n{state['task']}\n\nPlan:\n{json.dumps(state['plan'], indent=2)}"

    # ---- worker nodes ---------------------------------------------------------------------------------

    def planner(state):
        plan, event = ask("planner", Plan, f"Task:\n{state['task']}")
        return {"plan": plan.model_dump(), "rounds": 0, "history": [{**event, "files": [f.path for f in plan.files]}]}

    def coder(state):
        ws = Workspace(state["workspace"])
        user = f"{brief(state)}\n\nCurrent solution files:\n{dump(ws.files(tests=False))}"
        if state.get("coder_feedback"):
            user += f"\n\nTest files:\n{dump(ws.files(tests=True))}\n\nWHAT TO CHANGE:\n{state['coder_feedback']}"
        result, event = ask("coder", CodeResult, user)
        errors = write_files(state, result.files, tests=False)
        return {"coder_feedback": "", "history": [{**event, "wrote": [f.path for f in result.files],
                                                   "notes": result.notes, "errors": errors}]}

    def tester(state):
        # Runs in parallel with the coder on the first pass, so it tests the plan, not the code.
        ws = Workspace(state["workspace"])
        user = brief(state)
        if state.get("tester_feedback"):
            user += (f"\n\nYour current tests:\n{dump(ws.files(tests=True))}\n\nWHAT TO CHANGE:\n{state['tester_feedback']}"
                     f"\n\nLast test output:\n{state.get('test_output', '')[-3000:]}")
        suite, event = ask("tester", TestSuite, user)
        errors = write_files(state, suite.files, tests=True)
        return {"tester_feedback": "", "history": [{**event, "wrote": [f.path for f in suite.files],
                                                    "notes": suite.notes, "errors": errors}]}

    def run_tests(state):
        passed, output = Workspace(state["workspace"]).run_tests()
        summary = next((line for line in reversed(output.splitlines()) if line.startswith(("OK", "FAILED"))), "no result")
        return {"test_passed": passed, "test_output": output, "phase": "tested",
                "history": [{"node": "run_tests", "passed": passed, "result": summary}]}

    def reviewer(state):
        ws = Workspace(state["workspace"])
        user = (f"{brief(state)}\n\nSolution:\n{dump(ws.files(tests=False))}\n\nTests:\n{dump(ws.files(tests=True))}"
                f"\n\nTest output:\n{state['test_output'][-1500:]}")
        review, event = ask("reviewer", Review, user)
        return {"review": review.model_dump(), "phase": "reviewed",
                "history": [{**event, "verdict": review.verdict, "issues": review.issues}]}

    def static_checks(state):
        findings = static_findings(Workspace(state["workspace"]).files(tests=False), state["plan"])
        return {"checks": findings, "history": [{"node": "static_checks", "findings": findings}]}

    # ---- the supervisor hub ---------------------------------------------------------------------------

    def supervisor(state):
        """Clear-cut cases are decided by rules; judgment calls go to the supervisor LLM, inside hard guards."""
        rounds, passed, review = state.get("rounds", 0), state.get("test_passed"), state.get("review") or {}

        def route(next_, reason, by, **extra):
            return {"next": next_, **extra, "history": [{"node": "supervisor", "next": next_, "by": by, "reason": reason}]}

        if state["phase"] == "tested" and passed:
            return route("review", "tests pass, review next", "rule")
        if state["phase"] == "reviewed" and review.get("verdict") == "APPROVE" and not state.get("checks"):
            return route("human", "approved by the reviewer and static checks are clean", "rule")
        if rounds >= state.get("max_rounds", 3):
            return route("human", f"out of fix rounds ({rounds})", "rule")

        situation = (f"Tests FAIL:\n{state['test_output'][-3000:]}" if state["phase"] == "tested" else
                     f"Tests pass. Review: {json.dumps(review)}\nStatic check findings: {state.get('checks') or 'none'}")
        files = Workspace(state["workspace"]).files()
        decision, event = ask("supervisor", Decision, f"{brief(state)}\n\nFiles:\n{dump(files)}\n\n{situation}\n\n"
                                                       f"Fix rounds used: {rounds} of {state.get('max_rounds', 3)}")
        next_, by = decision.next, "llm"
        if next_ == "human" and not passed:
            next_, by = "fix_code", "llm, overridden: failing tests never go to the human while rounds are left"
        update = route(next_, decision.reason, by, rounds=rounds + 1 if next_ != "human" else rounds)
        update["history"] = [{**event, **update["history"][0]}]
        if next_ == "fix_code":
            failure = "" if passed else f"\n\nFailing test output:\n{state['test_output'][-2000:]}"
            update["coder_feedback"] = decision.instructions + failure
        elif next_ == "fix_tests":
            update["tester_feedback"] = decision.instructions
        return update

    def human_gate(state):
        # Pauses the graph; the CLI resumes it with Command(resume={"action": ..., "feedback": ...}).
        decision = interrupt({"files": list(Workspace(state["workspace"]).files()), "test_passed": state.get("test_passed"),
                              "review": state.get("review"), "checks": state.get("checks"), "rounds": state.get("rounds", 0)})
        action = decision.get("action")
        if action not in ("approve", "revise", "reject"):
            raise AgentError(f"Unknown human decision {decision!r}")
        update = {"approval": {"approve": "approved", "revise": "revise", "reject": "rejected"}[action],
                  "history": [{"node": "human_gate", "action": action, "feedback": decision.get("feedback", "")}]}
        if action == "revise":
            update["coder_feedback"] = "A human reviewer asks for changes:\n" + (decision.get("feedback") or "improve the code")
        return update

    def publish(state):
        ws = Workspace(state["workspace"])
        name = "-".join(Path(p).stem for p in ws.files(tests=False)) or "result"
        target = Path(publish_dir) / name
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(ws.root, target, ignore=shutil.ignore_patterns("__pycache__"))
        review = state.get("review") or {}
        (target / "REPORT.md").write_text(
            f"# {state['plan']['summary']}\n\nTask: {state['task']}\n\n"
            f"- Tests passed: {state.get('test_passed')}\n- Fix rounds: {state.get('rounds', 0)}\n"
            f"- Review: {review.get('verdict')} {review.get('issues') or ''}\n"
            f"- Static checks: {state.get('checks') or 'clean'}\n\n"
            f"## Acceptance criteria\n" + "".join(f"- {c}\n" for c in state["plan"]["acceptance_criteria"]) +
            f"\n## Last test run\n```\n{state.get('test_output', '')[-3000:]}\n```\n", encoding="utf-8")
        return {"published_path": str(target), "history": [{"node": "publish", "path": str(target)}]}

    # ---- wiring -------------------------------------------------------------------------------------------

    def after_supervisor(state):
        return {"review": ["reviewer", "static_checks"], "fix_code": "coder", "fix_tests": "tester",
                "human": "human_gate"}[state["next"]]

    def after_human(state):
        return {"approved": "publish", "revise": "coder", "rejected": END}[state["approval"]]

    g = StateGraph(CrewState)
    for node in (planner, coder, tester, run_tests, reviewer, static_checks, supervisor, human_gate, publish):
        g.add_node(node.__name__, node)
    g.add_edge(START, "planner")
    g.add_edge("planner", "coder")       # fan-out: coder and tester work in parallel from the plan
    g.add_edge("planner", "tester")
    g.add_edge("coder", "run_tests")     # fan-in: run_tests runs once after whichever workers ran this step
    g.add_edge("tester", "run_tests")
    g.add_edge("run_tests", "supervisor")
    g.add_conditional_edges("supervisor", after_supervisor, ["reviewer", "static_checks", "coder", "tester", "human_gate"])
    g.add_edge("reviewer", "supervisor")      # fan-in: LLM review and static checks run in parallel
    g.add_edge("static_checks", "supervisor")
    g.add_conditional_edges("human_gate", after_human, ["publish", "coder", END])
    g.add_edge("publish", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
