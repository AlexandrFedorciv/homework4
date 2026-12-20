"""Pydantic schemas for every agent's structured output."""
from typing import Literal

from pydantic import BaseModel, Field


class FileSpec(BaseModel):
    path: str = Field(description="Relative path of a .py file, e.g. roman.py")
    purpose: str


class Plan(BaseModel):
    summary: str = Field(description="One paragraph: what will be built")
    files: list[FileSpec] = Field(description="Solution files to create (not tests)")
    functions: list[str] = Field(description="Public signatures, e.g. 'to_roman(n: int) -> str' in roman.py")
    acceptance_criteria: list[str] = Field(description="Concrete, testable behaviours")
    edge_cases: list[str] = Field(description="Inputs that must be handled, incl. invalid ones")


class FileOut(BaseModel):
    path: str
    content: str = Field(description="The complete file content")


class CodeResult(BaseModel):
    files: list[FileOut] = Field(description="Solution files to write; full content, never test_*.py")
    notes: str = Field(description="What you did, 1-3 sentences")


class TestSuite(BaseModel):
    __test__ = False  # not a pytest class
    files: list[FileOut] = Field(description="unittest files named test_*.py")
    notes: str = Field(description="What the tests cover, 1-3 sentences")


class Review(BaseModel):
    verdict: Literal["APPROVE", "CHANGES"]
    issues: list[str] = Field(description="Concrete problems that must be fixed; empty when APPROVE")


class Decision(BaseModel):
    next: Literal["fix_code", "fix_tests", "human"] = Field(
        description="fix_code: the solution is wrong; fix_tests: a test contradicts the plan; human: good enough, ask the human")
    reason: str = Field(description="Why, in one sentence")
    instructions: str = Field(default="", description="Exactly what the chosen worker must change (empty for human)")
