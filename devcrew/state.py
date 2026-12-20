"""The shared state every node reads from and writes to."""
import operator
from typing import Annotated, TypedDict


class CrewState(TypedDict, total=False):
    task: str               # input
    max_rounds: int         # loop guard: how many fix rounds the coder gets
    workspace: str          # folder with the code and tests
    plan: dict              # planner -> coder, tester, reviewer
    tests_written: bool     # tester
    test_passed: bool       # run_tests (computed in code, not by a model)
    test_output: str        # run_tests -> coder, tester, reviewer, human
    tests_wrong: str        # coder -> tester: reason the tests contradict the plan
    feedback: str           # run_tests / reviewer / human -> coder; cleared by the coder
    review: dict            # reviewer -> router, human
    rounds: int             # coder fix rounds so far
    approval: str           # human gate: approved / revise / rejected
    published_path: str     # publish
    history: Annotated[list[dict], operator.add]  # append-only event log of every node
