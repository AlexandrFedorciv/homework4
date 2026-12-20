"""The shared state every node reads from and writes to."""
import operator
from typing import Annotated, TypedDict


class CrewState(TypedDict, total=False):
    task: str               # input
    max_rounds: int         # loop guard: how many fix rounds the supervisor may order
    workspace: str          # folder with the code and tests
    plan: dict              # planner -> everyone
    test_passed: bool       # run_tests (computed in code, not by a model)
    test_output: str        # run_tests -> supervisor, workers, human
    phase: str              # "tested" (run_tests) or "reviewed" (reviewer): what the supervisor is judging
    review: dict            # reviewer -> supervisor, human
    checks: list[str]       # static_checks -> supervisor, human (findings; empty = clean)
    next: str               # supervisor's routing decision
    coder_feedback: str     # supervisor / human -> coder
    tester_feedback: str    # supervisor -> tester
    rounds: int             # fix rounds ordered so far
    approval: str           # human gate: approved / revise / rejected
    published_path: str     # publish
    history: Annotated[list[dict], operator.add]  # append-only event log; parallel nodes may append in one step
