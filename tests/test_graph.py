"""Offline graph tests: the real LangGraph graph, real test runs, scripted fake models. Run: pytest -v"""
from langgraph.types import Command

from devcrew.graph import build_graph
from devcrew.models import CodeResult, FileOut, Plan, Review, TestSuite
from devcrew.workspace import Workspace

PLAN = Plan(summary="add two numbers", files=[{"path": "calc.py", "purpose": "add"}], functions=["add(a, b) in calc.py"],
            acceptance_criteria=["add(2, 3) == 5"], edge_cases=[])
BUGGY = CodeResult(files=[FileOut(path="calc.py", content="def add(a, b):\n    return a - b\n")], notes="v1")
FIXED = CodeResult(files=[FileOut(path="calc.py", content="def add(a, b):\n    return a + b\n")], notes="fixed")
TESTS = TestSuite(files=[FileOut(path="test_calc.py", content=(
    "import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n"
    "    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n"))], notes="1 test")


class FakeLLM:
    """Hands out the next scripted answer for its role; None simulates an answer that fails to parse."""
    def __init__(self, scripts, role):
        self.scripts, self.role = scripts, role

    def with_structured_output(self, schema, include_raw=False):
        return self

    def invoke(self, messages):
        self.scripts.setdefault(f"{self.role}_prompts", []).append(messages[-1].content)
        parsed = self.scripts[self.role].pop(0)
        return {"raw": None, "parsed": parsed, "parsing_error": None if parsed else "bad json"}


def run(scripts, tmp_path, decisions=(), max_rounds=3):
    graph = build_graph(lambda role: FakeLLM(scripts, role), publish_dir=tmp_path / "published")
    config = {"configurable": {"thread_id": "t"}}
    payload = {"task": "write add()", "max_rounds": max_rounds, "workspace": str(tmp_path / "ws"), "history": []}
    decisions = list(decisions)
    while True:
        graph.invoke(payload, config)
        state = graph.get_state(config)
        if not state.interrupts:
            return state.values
        payload = Command(resume=decisions.pop(0))


def nodes(values):
    return [e["node"] for e in values["history"]]


def test_full_loop_test_fail_review_changes_human_revise_then_publish(tmp_path):
    scripts = {
        "planner": [None, PLAN],                                  # first answer unparseable -> retried
        "coder": [BUGGY, FIXED, FIXED, FIXED],
        "tester": [TESTS],
        "reviewer": [Review(verdict="CHANGES", issues=["add a docstring"]), Review(verdict="APPROVE", issues=[]),
                     Review(verdict="APPROVE", issues=[])],
    }
    values = run(scripts, tmp_path, [{"action": "revise", "feedback": "rename nothing, add type hints"}, {"action": "approve"}])
    assert nodes(values) == ["planner", "coder", "tester", "run_tests", "coder", "run_tests", "reviewer", "coder",
                             "run_tests", "reviewer", "human_gate", "coder", "run_tests", "reviewer", "human_gate", "publish"]
    assert values["test_passed"] and values["approval"] == "approved" and values["rounds"] == 3
    assert "The tests fail" in scripts["coder_prompts"][1]           # test output reached the coder
    assert "add a docstring" in scripts["coder_prompts"][2]          # review issues reached the coder
    assert "add type hints" in scripts["coder_prompts"][3]           # human feedback reached the coder
    published = tmp_path / "published" / "calc"
    assert (published / "calc.py").exists() and "Tests passed: True" in (published / "REPORT.md").read_text()


def test_out_of_rounds_goes_to_human_and_reject_publishes_nothing(tmp_path):
    scripts = {"planner": [PLAN], "coder": [BUGGY, BUGGY], "tester": [TESTS], "reviewer": []}
    values = run(scripts, tmp_path, [{"action": "reject"}], max_rounds=1)
    assert nodes(values) == ["planner", "coder", "tester", "run_tests", "coder", "run_tests", "human_gate"]
    assert not values["test_passed"] and values["approval"] == "rejected"
    assert not (tmp_path / "published").exists()


def test_coder_blames_tests_and_tester_fixes_them(tmp_path):
    wrong = TestSuite(files=[FileOut(path="test_calc.py", content=TESTS.files[0].content.replace("5)", "6)"))], notes="")
    blame = FIXED.model_copy(update={"tests_wrong": "add(2, 3) must be 5 per the plan, the test expects 6"})
    scripts = {"planner": [PLAN], "coder": [FIXED, blame], "tester": [wrong, TESTS],
               "reviewer": [Review(verdict="APPROVE", issues=[])]}
    values = run(scripts, tmp_path, [{"action": "approve"}])
    assert nodes(values)[:7] == ["planner", "coder", "tester", "run_tests", "coder", "tester", "run_tests"]
    assert "the test expects 6" in scripts["tester_prompts"][1]
    assert values["test_passed"]


def test_role_separation_and_path_traversal_are_enforced(tmp_path):
    evil = CodeResult(files=[FileOut(path="../evil.py", content="x"), FileOut(path="test_x.py", content="x")] + FIXED.files, notes="")
    scripts = {"planner": [PLAN], "coder": [evil], "tester": [TESTS], "reviewer": [Review(verdict="APPROVE", issues=[])]}
    values = run(scripts, tmp_path, [{"action": "approve"}])
    errors = values["history"][1]["errors"]
    assert any("only .py files inside the workspace" in e for e in errors)
    assert any("may not write test files" in e for e in errors)
    assert not (tmp_path / "evil.py").exists() and values["test_passed"]


def test_workspace_test_runner_reports_zero_tests_as_failure(tmp_path):
    passed, output = Workspace(tmp_path).run_tests()
    assert not passed and "Ran 0 tests" in output
