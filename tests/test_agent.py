"""Tests for the LangGraph agent. They use a fake index and a scripted LLM, so no API calls."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent import MAX_ATTEMPTS, run  # noqa: E402
from retrieval import Chunk  # noqa: E402


class FakeIndex:
    """Returns a canned passage per query. Queries not in the table return a distractor."""

    def __init__(self, table: dict[str, list[Chunk]]) -> None:
        self.table = table
        self.queries: list[str] = []

    def search(self, query: str, k: int = 5):
        self.queries.append(query)
        chunks = self.table.get(query, [Chunk("noise", 0, "unrelated text")])
        return [(c, 1.0) for c in chunks[:k]]


class ScriptedLLM:
    """Answers the grading, rewriting and answering prompts by looking at the prompt text."""

    def __init__(self, verdicts: list[str], rewrite_to: str = "better query") -> None:
        self.verdicts = list(verdicts)
        self.rewrite_to = rewrite_to
        self.calls: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.calls.append(prompt)
        if prompt.startswith("Decide whether"):
            return self.verdicts.pop(0)
        if prompt.startswith("The search below"):
            return self.rewrite_to
        return "The window is 120 words [1]."


EVIDENCE = [Chunk("paper-a", 3, "Windowed attention costs O(n w d) per layer.")]


def test_answers_in_one_pass_when_grader_says_enough():
    index = FakeIndex({"windowed attention complexity": EVIDENCE})
    llm = ScriptedLLM(verdicts=["enough"])
    state = run("windowed attention complexity", index, llm)
    assert state["answer"] == "The window is 120 words [1]."
    assert state["attempts"] == 1
    assert index.queries == ["windowed attention complexity"]


def test_rewrites_and_retrieves_again_when_insufficient():
    index = FakeIndex({"local window self-attention cost": EVIDENCE})
    llm = ScriptedLLM(verdicts=["insufficient", "enough"], rewrite_to="local window self-attention cost")
    state = run("windowed attention complexity", index, llm)
    assert state["attempts"] == 2
    assert index.queries == ["windowed attention complexity", "local window self-attention cost"]
    assert any(step.startswith("rewrite:") for step in state["trace"])


def test_stops_after_max_attempts_even_if_still_insufficient():
    index = FakeIndex({})
    llm = ScriptedLLM(verdicts=["insufficient"] * MAX_ATTEMPTS, rewrite_to="another query")
    state = run("unanswerable question", index, llm)
    assert state["attempts"] == MAX_ATTEMPTS
    assert state["answer"]  # it still answers, saying what it found
    assert len(index.queries) == MAX_ATTEMPTS


def test_grader_reply_is_read_as_insufficient_unless_it_starts_with_enough():
    index = FakeIndex({"q": EVIDENCE})
    llm = ScriptedLLM(verdicts=["Not enough information.", "enough"], rewrite_to="q")
    state = run("q", index, llm)
    assert state["attempts"] == 2
