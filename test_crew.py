"""Offline checks with scripted fake models (one script per agent instance). No key needed. Run: python test_crew.py"""
import tempfile
from pathlib import Path

from crew import run

BUGGY = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"
TESTS = "import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n"


class ScriptedChat:
    """Returns one scripted tool call per turn and records every tool result it gets back."""
    def __init__(self, calls):
        self.calls, self.seen = list(calls), []

    def turn(self, user_text=None, results=()):
        self.seen += [(out, err) for _, out, err in results]
        name, args = self.calls.pop(0)
        return "", [(f"c{len(self.seen)}", name, args)]


def factory(scripts, made):
    """scripts: {agent name: [script for 1st instance, script for 2nd, ...]}"""
    def make(name, system, tools):
        chat = ScriptedChat(scripts[name].pop(0))
        made.append((name, chat))
        return chat
    return make


def fin(text):
    return ("finish", {"report": text})


def main():
    scripts = {
        "orchestrator": [[
            ("delegate", {"agent": "coder", "task": "write calc.py with add(a, b)"}),
            ("delegate", {"agent": "tester", "task": "test calc.add"}),
            ("final_answer", {"status": "done", "summary": "too early"}),          # tests fail -> refused
            ("delegate", {"agent": "nobody", "task": "x"}),                          # unknown agent -> error
            ("delegate", {"agent": "coder", "task": "add() subtracts, fix it"}),
            ("delegate", {"agent": "reviewer", "task": "review calc.py"}),
            ("final_answer", {"status": "done", "summary": "add() works"}),
        ]],
        "coder": [
            [("write_file", {"path": "../evil.py", "content": "x"}),                  # outside workspace -> error
             ("write_file", {"path": "test_calc.py", "content": "x"}),                # coder can't write tests
             ("write_file", {"path": "calc.py", "content": BUGGY}), fin("wrote calc.py")],
            [("read_file", {"path": "calc.py"}), ("write_file", {"path": "calc.py", "content": FIXED}),
             ("run_tests", {}), fin("fixed")],
        ],
        "tester": [[("write_file", {"path": "test_calc.py", "content": TESTS}), ("run_tests", {}), fin("1 test, fails")]],
        "reviewer": [[("read_file", {"path": "calc.py"}), ("bogus", {}), fin("APPROVE")]],
    }
    made = []
    result = run("write add()", factory(scripts, made), Path(tempfile.mkdtemp()))
    chats = dict(made[:1])
    orch = chats["orchestrator"]
    errors = [out for _, c in made for out, err in c.seen if err]

    assert result["status"] == "done" and result["tests_passed"], result
    assert result["delegations"] == ["coder", "tester", "coder", "reviewer"], result["delegations"]
    assert any("Tests do not pass" in e for e in errors), "early final_answer must be refused"
    assert any("Unknown agent" in e for e in errors)
    assert any("only .py files inside the workspace" in e for e in errors), "path traversal must be blocked"
    assert any("only test_*.py" in e for e in errors), "coder must not write tests"
    assert any("Unknown tool" in e for e in errors)
    assert any("[tester report]" in out and "fails" in out for out, _ in orch.seen), "worker report reaches orchestrator"
    assert all(not c.calls for _, c in made), "every scripted call was used"

    # Step limit: the orchestrator never finishes -> clean "failed", no crash.
    loop = {"orchestrator": [[("delegate", {"agent": "x", "task": "y"})] * 3]}
    result = run("loop", factory(loop, []), Path(tempfile.mkdtemp()), max_steps=2)
    assert result["status"] == "failed" and not result["tests_passed"], result
    print("all tests passed")


if __name__ == "__main__":
    main()
