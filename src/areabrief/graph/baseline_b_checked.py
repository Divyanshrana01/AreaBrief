# Baseline B with the agent's writer and figure check. Code still runs every tool with default settings.
# The only difference from the agent is who chooses the look-ups, so the comparison is fair.
from langchain_openai import ChatOpenAI
from langgraph.graph import START, StateGraph

from areabrief.graph.agent import AgentState, add_writer
from areabrief.graph.baseline_b import find_postcodes, run_all_tools
from areabrief.toollog import ToolLog


def build_graph(llm: ChatOpenAI, log: ToolLog):
    def run_tools(state: AgentState) -> dict:
        run_all_tools(find_postcodes(state["question"]), log)
        return {"steps": 0}

    graph = StateGraph(AgentState)
    graph.add_node("run_tools", run_tools)
    add_writer(graph, llm, log)
    graph.add_edge(START, "run_tools")
    graph.add_edge("run_tools", "finalize")
    return graph.compile()
