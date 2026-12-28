# Baseline A: one LLM call and no tools. Shows what the model knows on its own.
from typing import TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from areabrief.graph.briefing import write_briefing
from areabrief.schemas import Briefing
from areabrief.toollog import ToolLog

NO_TOOLS = "You have no tool results. Answer from your own knowledge as well as you can."


# What one run carries from start to end.
class State(TypedDict, total=False):
    question: str
    briefing: Briefing
    usage: dict[str, int]


# log is not used here, but every system is built the same way so the eval can swap them.
def build_graph(llm: ChatOpenAI, log: ToolLog):
    # Send the question straight to the LLM.
    def answer(state: State) -> State:
        briefing, usage = write_briefing(llm, state["question"], NO_TOOLS)
        return {"briefing": briefing, "usage": usage}

    graph = StateGraph(State)
    graph.add_node("answer", answer)
    graph.add_edge(START, "answer")
    graph.add_edge("answer", END)
    return graph.compile()
