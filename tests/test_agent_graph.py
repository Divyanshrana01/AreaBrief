# Tests for the agent's wiring. The nodes are still empty, so these only check the map, not the answers.
from langchain_core.messages import AIMessage, HumanMessage

from areabrief.graph.agent import MAX_STEPS, build_graph, route_after_agent


# A reply from the LLM that asks for one tool, like a real tool call would look.
def tool_call_reply():
    return AIMessage(
        content="",
        tool_calls=[{"name": "lookup_postcode", "args": {"postcode": "CH1 2HU"}, "id": "t1"}],
    )


# The graph should have exactly the four planned nodes, plus LangGraph's start and end.
def test_graph_has_planned_nodes():
    nodes = set(build_graph().get_graph().nodes)
    assert nodes == {"__start__", "agent", "tools", "finalize", "check_citations", "__end__"}


# The graph should have exactly these connections.
def test_graph_has_planned_edges():
    edges = {(e.source, e.target) for e in build_graph().get_graph().edges}
    assert edges == {
        ("__start__", "agent"),
        ("agent", "tools"),
        ("agent", "finalize"),
        ("tools", "agent"),
        ("finalize", "check_citations"),
        ("check_citations", "__end__"),
    }


# If the LLM asks for a tool, the next step is tools.
def test_route_goes_to_tools_when_asked():
    state = {"messages": [tool_call_reply()], "steps": 0}
    assert route_after_agent(state) == "tools"


# If the LLM's reply asks for no tools, the next step is finalize.
def test_route_goes_to_finalize_without_tool_call():
    state = {"messages": [AIMessage(content="done")], "steps": 0}
    assert route_after_agent(state) == "finalize"


# At the step limit the agent must stop, even if it still asks for a tool.
def test_route_stops_at_step_limit():
    state = {"messages": [tool_call_reply()], "steps": MAX_STEPS}
    assert route_after_agent(state) == "finalize"


# With empty nodes, a run should still go start to end without crashing.
def test_empty_graph_runs_end_to_end():
    result = build_graph().invoke(
        {"messages": [HumanMessage(content="What is CH1 2HU like?")], "steps": 0, "tool_log": [], "briefing": None}
    )
    assert result["briefing"] is None
