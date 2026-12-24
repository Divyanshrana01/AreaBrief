# Tests for the agent, with a fake LLM and a fake tool, so nothing calls Groq.
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from areabrief.graph import agent
from areabrief.graph.agent import MAX_STEPS, route_after_agent
from areabrief.schemas import Briefing, Finding
from areabrief.toollog import ToolLog


# A reply from the LLM that asks for one tool, like a real tool call would look.
def tool_call_reply():
    return AIMessage(
        content="",
        tool_calls=[{"name": "lookup_postcode", "args": {"postcode": "CH1 2HU"}, "id": "t1"}],
    )


class Found(BaseModel):
    easting: int = 340000


def lookup_postcode(postcode: str) -> Found:
    return Found()


# Stands in for the LLM: gives back the prepared replies one at a time.
class FakeLLM:
    def __init__(self, *replies):
        self.replies = list(replies)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        # A real LLM sends a new message each time, so give each copy no id.
        return reply.model_copy(update={"id": None})


def build_graph(*replies, log=None):
    return agent.build_graph(FakeLLM(*replies), log or ToolLog({"lookup_postcode": lookup_postcode}))


# Swap the real answer writer for one that cites the first tool call.
def fake_writer(llm, question, evidence):
    finding = Finding(claim="Easting", value=340000, call_id="c1", source="s")
    briefing = Briefing(question=question, postcodes=[], findings=[finding], summary=evidence, caveats=[])
    return briefing, {"llm_calls": 1, "input_tokens": 10, "output_tokens": 5}


# The graph should have exactly the four planned nodes, plus LangGraph's start and end.
def test_graph_has_planned_nodes():
    nodes = set(build_graph(AIMessage(content="done")).get_graph().nodes)
    assert nodes == {"__start__", "agent", "tools", "finalize", "check_citations", "__end__"}


# The graph should have exactly these connections.
def test_graph_has_planned_edges():
    edges = {(e.source, e.target) for e in build_graph(AIMessage(content="done")).get_graph().edges}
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


# A full run: ask for a tool, read it, say done, write the answer, check it.
def test_full_run(monkeypatch):
    monkeypatch.setattr(agent, "write_briefing", fake_writer)
    state = build_graph(tool_call_reply(), AIMessage(content="done")).invoke({"question": "Where is CH1 2HU?"})
    assert state["steps"] == 2
    assert state["usage"] == {"llm_calls": 3, "input_tokens": 10, "output_tokens": 5}
    assert '"call_id": "c1"' in state["briefing"].summary
    assert [check.passed for check in state["citations"]] == [True]


# An LLM that never stops asking is cut off at the step limit.
def test_runaway_is_stopped(monkeypatch):
    monkeypatch.setattr(agent, "write_briefing", fake_writer)
    log = ToolLog({"lookup_postcode": lookup_postcode})
    state = build_graph(tool_call_reply(), log=log).invoke({"question": "q"})
    assert state["steps"] == MAX_STEPS
    assert len(log.calls) == MAX_STEPS - 1
