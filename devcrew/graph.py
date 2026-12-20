"""The LangGraph StateGraph: planner -> coder <-> tester/test run <-> reviewer -> human gate -> publish."""
import json
import shutil
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .models import CodeResult, Plan, Review, TestSuite
from .state import CrewState
from .workspace import Workspace, WorkspaceError, dump

PROMPTS = Path(__file__).parent.parent / "prompts"


class AgentError(Exception):
    pass


def build_graph(llm_for, publish_dir="output/published", checkpointer=None):
    """llm_for(role) returns a LangChain chat model (or a fake with .with_structured_output)."""

    def ask(role, schema, user):
        """One structured call; a parse failure is retried once with the error shown to the model."""
        system = (PROMPTS / f"{role}.md").read_text(encoding="utf-8")
        messages = [SystemMessage(system), HumanMessage(user)]
        runnable = llm_for(role).with_structured_output(schema, include_raw=True)
        for attempt in range(2):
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

    def plan_text(state):
        return json.dumps(state["plan"], indent=2)

    # ---- nodes ------------------------------------------------------------------------------------------

    def planner(state):
        plan, event = ask("planner", Plan, f"Task:\n{state['task']}")
        return {"plan": plan.model_dump(), "rounds": 0, "history": [{**event, "files": [f.path for f in plan.files]}]}

    def coder(state):
        ws = Workspace(state["workspace"])
        fixing = bool(state.get("feedback"))
        user = f"Task:\n{state['task']}\n\nPlan:\n{plan_text(state)}\n\nCurrent solution files:\n{dump(ws.files(tests=False))}"
        if fixing:
            user += f"\n\nTest files:\n{dump(ws.files(tests=True))}\n\nFEEDBACK TO ADDRESS:\n{state['feedback']}"
        result, event = ask("coder", CodeResult, user)
        errors = write_files(state, result.files, tests=False)
        return {"feedback": "", "tests_wrong": result.tests_wrong.strip(), "rounds": state.get("rounds", 0) + fixing,
                "history": [{**event, "round": state.get("rounds", 0) + fixing, "wrote": [f.path for f in result.files],
                             "notes": result.notes, "tests_wrong": result.tests_wrong, "errors": errors}]}

    def tester(state):
        ws = Workspace(state["workspace"])
        user = f"Task:\n{state['task']}\n\nPlan:\n{plan_text(state)}\n\nSolution files (for names only):\n{dump(ws.files(tests=False))}"
        if state.get("tests_wrong"):
            user += (f"\n\nYour current tests:\n{dump(ws.files(tests=True))}\n\nThe coder says a test is wrong:\n"
                     f"{state['tests_wrong']}\n\nLast test output:\n{state.get('test_output', '')}")
        suite, event = ask("tester", TestSuite, user)
        errors = write_files(state, suite.files, tests=True)
        return {"tests_written": True, "tests_wrong": "",
                "history": [{**event, "wrote": [f.path for f in suite.files], "notes": suite.notes, "errors": errors}]}

    def run_tests(state):
        passed, output = Workspace(state["workspace"]).run_tests()
        summary = next((line for line in reversed(output.splitlines()) if line.startswith(("OK", "FAILED"))), "no result")
        return {"test_passed": passed, "test_output": output,
                "feedback": "" if passed else f"The tests fail. Output:\n{output[-3000:]}",
                "history": [{"node": "run_tests", "passed": passed, "result": summary}]}

    def reviewer(state):
        ws = Workspace(state["workspace"])
        user = (f"Task:\n{state['task']}\n\nPlan:\n{plan_text(state)}\n\nSolution:\n{dump(ws.files(tests=False))}\n\n"
                f"Tests:\n{dump(ws.files(tests=True))}\n\nTest output:\n{state['test_output'][-1500:]}")
        review, event = ask("reviewer", Review, user)
        changes = review.verdict == "CHANGES" and review.issues
        return {"review": review.model_dump(),
                "feedback": "Reviewer asks for changes:\n- " + "\n- ".join(review.issues) if changes else "",
                "history": [{**event, "verdict": review.verdict, "issues": review.issues}]}

    def human_gate(state):
        # Pauses the graph; the CLI resumes it with Command(resume={"action": ..., "feedback": ...}).
        decision = interrupt({"files": list(Workspace(state["workspace"]).files()), "test_passed": state.get("test_passed"),
                              "test_result": state["history"][-1] if state.get("history") else None,
                              "review": state.get("review"), "rounds": state.get("rounds", 0)})
        action = decision.get("action")
        if action not in ("approve", "revise", "reject"):
            raise AgentError(f"Unknown human decision {decision!r}")
        update = {"approval": {"approve": "approved", "revise": "revise", "reject": "rejected"}[action],
                  "history": [{"node": "human_gate", "action": action, "feedback": decision.get("feedback", "")}]}
        if action == "revise":
            update["feedback"] = "A human reviewer asks for changes:\n" + (decision.get("feedback") or "improve the code")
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
            f"- Review: {review.get('verdict')} {review.get('issues') or ''}\n\n"
            f"## Acceptance criteria\n" + "".join(f"- {c}\n" for c in state["plan"]["acceptance_criteria"]) +
            f"\n## Last test run\n```\n{state.get('test_output', '')[-3000:]}\n```\n", encoding="utf-8")
        return {"published_path": str(target), "history": [{"node": "publish", "path": str(target)}]}

    # ---- routing ----------------------------------------------------------------------------------------

    def budget_left(state):
        return state.get("rounds", 0) < state.get("max_rounds", 3)

    def after_coder(state):
        if not state.get("tests_written") or (state.get("tests_wrong") and budget_left(state)):
            return "tester"
        return "run_tests"

    def after_tests(state):
        if state["test_passed"]:
            return "reviewer"
        return "coder" if budget_left(state) else "human_gate"  # out of rounds: a human decides

    def after_review(state):
        return "coder" if state.get("feedback") and budget_left(state) else "human_gate"

    def after_human(state):
        return {"approved": "publish", "revise": "coder", "rejected": END}[state["approval"]]

    g = StateGraph(CrewState)
    for node in (planner, coder, tester, run_tests, reviewer, human_gate, publish):
        g.add_node(node.__name__, node)
    g.add_edge(START, "planner")
    g.add_edge("planner", "coder")
    g.add_conditional_edges("coder", after_coder, ["tester", "run_tests"])
    g.add_edge("tester", "run_tests")
    g.add_conditional_edges("run_tests", after_tests, ["reviewer", "coder", "human_gate"])
    g.add_conditional_edges("reviewer", after_review, ["coder", "human_gate"])
    g.add_conditional_edges("human_gate", after_human, ["publish", "coder", END])
    g.add_edge("publish", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
