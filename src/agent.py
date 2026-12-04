"""Agentic RAG with LangGraph.

The graph retrieves passages, asks the LLM whether they are enough to answer, and if not,
rewrites the query and retrieves again (at most MAX_ATTEMPTS times). Then it answers from the
passages with bracketed citations, the same citation format used by generate.py.

The LLM is passed in as a plain function (prompt -> text), so the graph can be tested without
the API. claude_llm() builds the real one from ANTHROPIC_API_KEY.

Usage (from the repository root, needs ANTHROPIC_API_KEY):
    python src/agent.py "What complexity does windowed attention achieve?"
"""

import sys
from pathlib import Path
from typing import Callable, TypedDict

from langgraph.graph import END, StateGraph

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import MODEL, client, format_passages, text_of  # noqa: E402

MAX_ATTEMPTS = 2

GRADE_PROMPT = """Decide whether the numbered passages contain enough information to answer the question.
Reply with exactly one word: "enough" or "insufficient".

Passages:
{passages}

Question: {question}"""

REWRITE_PROMPT = """The search below did not find passages that answer the question.
Write one better search query for finding the passage that answers it. Use the technical terms
a paper would use. Reply with the query only.

Question: {question}
Previous query: {previous}"""

ANSWER_PROMPT = """Answer the question using only the passages below. Cite the passage number in brackets
after each claim, for example [2]. If the passages do not contain the answer, say so.

{passages}

Question: {question}"""


class AgentState(TypedDict, total=False):
    question: str
    query: str
    hits: list
    verdict: str
    answer: str
    attempts: int
    trace: list[str]


def build_graph(index, llm: Callable[[str], str], k: int = 5):
    """Compile the agent. `index` needs .search(query, k) returning [(Chunk, score), ...]."""

    def retrieve(state: AgentState) -> dict:
        query = state.get("query") or state["question"]
        hits = index.search(query, k=k)
        return {
            "hits": hits,
            "attempts": state.get("attempts", 0) + 1,
            "trace": state.get("trace", []) + [f"retrieve: {query}"],
        }

    def grade(state: AgentState) -> dict:
        reply = llm(GRADE_PROMPT.format(question=state["question"], passages=format_passages(state["hits"])))
        verdict = "enough" if reply.strip().lower().startswith("enough") else "insufficient"
        return {"verdict": verdict, "trace": state["trace"] + [f"grade: {verdict}"]}

    def rewrite(state: AgentState) -> dict:
        previous = state.get("query") or state["question"]
        query = llm(REWRITE_PROMPT.format(question=state["question"], previous=previous)).strip()
        return {"query": query, "trace": state["trace"] + [f"rewrite: {query}"]}

    def answer(state: AgentState) -> dict:
        text = llm(ANSWER_PROMPT.format(passages=format_passages(state["hits"]), question=state["question"]))
        return {"answer": text.strip()}

    def route_after_grade(state: AgentState) -> str:
        if state["verdict"] == "enough" or state["attempts"] >= MAX_ATTEMPTS:
            return "answer"
        return "rewrite"

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("rewrite", rewrite)
    graph.add_node("answer", answer)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", route_after_grade, {"answer": "answer", "rewrite": "rewrite"})
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("answer", END)
    return graph.compile()


def run(question: str, index, llm: Callable[[str], str], k: int = 5) -> AgentState:
    """Run the agent once and return the final state (answer, hits, trace, attempts)."""
    graph = build_graph(index, llm, k=k)
    return graph.invoke({"question": question, "trace": [], "attempts": 0})


def claude_llm(max_tokens: int = 600) -> Callable[[str], str]:
    api = client()

    def call(prompt: str) -> str:
        msg = api.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return text_of(msg)

    return call


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    import json

    from evaluate import ROOT, load_chunks
    from retrieval import TfidfIndex

    papers = json.loads((ROOT / "data" / "papers.json").read_text(encoding="utf-8"))
    result = run(" ".join(sys.argv[1:]), TfidfIndex(load_chunks(papers)), claude_llm())
    print(result["answer"])
    print("\n".join(f"  {step}" for step in result["trace"]), file=sys.stderr)
