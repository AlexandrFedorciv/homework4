"""Offline graph tests: the real LangGraph graph, real test runs, scripted fake models. Run: pytest -v"""
from langgraph.types import Command

from devcrew.graph import build_graph, static_findings
from devcrew.models import CodeResult, Decision, FileOut, Plan, Review, TestSuite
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


APPROVE = Review(verdict="APPROVE", issues=[])
WRONG_TESTS = TestSuite(files=[FileOut(path="test_calc.py", content=TESTS.files[0].content.replace("5)", "6)"))], notes="")


def test_parallel_start_supervisor_fix_review_changes_human_revise_publish(tmp_path):
    scripts = {
        "planner": [None, PLAN],                                       # first answer unparseable -> retried
        "coder": [BUGGY, FIXED, FIXED, FIXED],
        "tester": [TESTS],
        "supervisor": [Decision(next="fix_code", reason="add subtracts", instructions="use +"),
                       Decision(next="fix_code", reason="real issue", instructions="add a docstring")],
        "reviewer": [Review(verdict="CHANGES", issues=["add a docstring"]), APPROVE, APPROVE],
    }
    values = run(scripts, tmp_path, [{"action": "revise", "feedback": "add type hints"}, {"action": "approve"}])
    # nodes of one parallel superstep are logged in either order: compare them as sets
    n = nodes(values)
    assert set(n[1:3]) == {"coder", "tester"}
    review = {"reviewer", "static_checks"}
    steps = n[3:]
    expected = ["run_tests", "supervisor", "coder", "run_tests", "supervisor", review, "supervisor",
                "coder", "run_tests", "supervisor", review, "supervisor", "human_gate",
                "coder", "run_tests", "supervisor", review, "supervisor", "human_gate", "publish"]
    got, i = [], 0
    while i < len(steps):
        if steps[i] in review:
            got.append(set(steps[i:i + 2]))
            i += 2
        else:
            got.append(steps[i])
            i += 1
    assert got == expected, got
    assert values["test_passed"] and values["approval"] == "approved" and values["rounds"] == 2
    assert "use +" in scripts["coder_prompts"][1] and "FAIL" in scripts["coder_prompts"][1]
    assert "add a docstring" in scripts["coder_prompts"][2]
    assert "add type hints" in scripts["coder_prompts"][3]             # human feedback reached the coder
    rules = [e for e in values["history"] if e["node"] == "supervisor" and e["by"] == "rule"]
    assert any(e["next"] == "review" for e in rules) and any(e["next"] == "human" for e in rules)
    published = tmp_path / "published" / "calc"
    assert (published / "calc.py").exists() and "Tests passed: True" in (published / "REPORT.md").read_text()


def test_supervisor_routes_to_tester_when_a_test_is_wrong(tmp_path):
    scripts = {"planner": [PLAN], "coder": [FIXED], "tester": [WRONG_TESTS, TESTS],
               "supervisor": [Decision(next="fix_tests", reason="plan says 5", instructions="expect 5, not 6")],
               "reviewer": [APPROVE]}
    values = run(scripts, tmp_path, [{"action": "approve"}])
    assert nodes(values)[3:7] == ["run_tests", "supervisor", "tester", "run_tests"]
    assert "expect 5, not 6" in scripts["tester_prompts"][1]
    assert values["test_passed"] and values["approval"] == "approved"


def test_supervisor_cannot_send_failing_code_to_the_human(tmp_path):
    scripts = {"planner": [PLAN], "coder": [BUGGY, FIXED], "tester": [TESTS], "reviewer": [APPROVE],
               "supervisor": [Decision(next="human", reason="looks fine")]}
    values = run(scripts, tmp_path, [{"action": "approve"}])
    sup = next(e for e in values["history"] if e["node"] == "supervisor")
    assert sup["next"] == "fix_code" and "overridden" in sup["by"]
    assert values["test_passed"]


def test_out_of_rounds_goes_to_human_and_reject_publishes_nothing(tmp_path):
    scripts = {"planner": [PLAN], "coder": [BUGGY, BUGGY], "tester": [TESTS],
               "supervisor": [Decision(next="fix_code", reason="still wrong", instructions="use +")]}
    values = run(scripts, tmp_path, [{"action": "reject"}], max_rounds=1)
    assert nodes(values)[3:] == ["run_tests", "supervisor", "coder", "run_tests", "supervisor", "human_gate"]
    assert values["history"][-2]["by"] == "rule" and not values["test_passed"] and values["approval"] == "rejected"
    assert not (tmp_path / "published").exists()


def test_role_separation_and_path_traversal_are_enforced(tmp_path):
    evil = CodeResult(files=[FileOut(path="../evil.py", content="x"), FileOut(path="test_x.py", content="x")] + FIXED.files, notes="")
    scripts = {"planner": [PLAN], "coder": [evil], "tester": [TESTS], "reviewer": [APPROVE]}
    values = run(scripts, tmp_path, [{"action": "approve"}])
    errors = next(e for e in values["history"] if e["node"] == "coder")["errors"]
    assert any("only .py files inside the workspace" in e for e in errors)
    assert any("may not write test files" in e for e in errors)
    assert not (tmp_path / "evil.py").exists() and values["test_passed"]


def test_static_checks():
    plan = PLAN.model_dump()
    assert static_findings({"calc.py": FIXED.files[0].content}, plan) == []
    bad = static_findings({"calc.py": "import subprocess\ndef sub(a, b):\n    return eval('a-b')\n"}, plan)
    assert any("risky import subprocess" in f for f in bad) and any("risky call eval()" in f for f in bad)
    assert any("'add' is not defined" in f for f in bad)
    assert static_findings({}, plan) == ["planned file calc.py is missing", "planned 'add' is not defined"]
    assert "syntax error" in static_findings({"calc.py": "def add(:"}, plan)[0]


def test_workspace_test_runner_reports_zero_tests_as_failure(tmp_path):
    passed, output = Workspace(tmp_path).run_tests()
    assert not passed and "Ran 0 tests" in output
