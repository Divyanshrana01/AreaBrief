# The agent's map: what it remembers, which steps it has, and how the steps connect.
# The nodes are empty for now. Each one gets filled in as the project grows.
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

# Most tool rounds the agent may take before it must stop and answer.
# shortcut: 8 is a placeholder guess, pick the real number once the eval shows how many rounds tasks need.
MAX_STEPS = 8


# Everything the agent remembers during one run. Each node reads it and returns the parts it changed.
class AgentState(TypedDict):
    # The chat so far: the question, the LLM's replies and the tool results.
    # add_messages means new messages are added to the list, not swapped in for it.
    messages: Annotated[list[AnyMessage], add_messages]
    # How many tool rounds have happened, so the step limit can be checked.
    steps: int
    # One record per tool call (call_id, tool, args, result), used later by the citation check.
    tool_log: list[dict[str, Any]]
    # The final answer. A plain dict for now; it becomes a Briefing once that schema exists.
    briefing: dict[str, Any] | None


# The LLM looks at the chat and either asks for tools or decides it has enough.
def agent(state: AgentState) -> dict[str, Any]:
    # TODO: call the LLM with the tools bound to it, return its reply and add 1 to steps.
    return {}


# Runs every tool the LLM asked for and adds the results to the chat.
def tools(state: AgentState) -> dict[str, Any]:
    # TODO: run each tool call through the tool log and return the results as tool messages.
    return {}


# Turns the chat and tool results into the final structured answer.
def finalize(state: AgentState) -> dict[str, Any]:
    # TODO: ask the LLM for a Briefing and save it in state["briefing"].
    return {}


# Checks that every number in the answer really came from a logged tool call.
def check_citations(state: AgentState) -> dict[str, Any]:
    # TODO: run the citation check and mark which findings pass or fail.
    return {}


# Decides where to go after the agent node: run tools, or stop and answer.
def route_after_agent(state: AgentState) -> Literal["tools", "finalize"]:
    # Stop if the agent has used up its tool rounds, even if it wants more.
    if state.get("steps", 0) >= MAX_STEPS:
        return "finalize"
    # Go to tools only if the LLM's last reply asked for at least one tool.
    last = state["messages"][-1] if state.get("messages") else None
    if last is not None and getattr(last, "tool_calls", None):
        return "tools"
    return "finalize"


# Wires the nodes together into a graph that can be run.
def build_graph():
    graph = StateGraph(AgentState)

    # The four steps of the agent.
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_node("finalize", finalize)
    graph.add_node("check_citations", check_citations)

    # Every run starts at the agent.
    graph.add_edge(START, "agent")
    # After the agent, the routing rule picks tools or finalize.
    graph.add_conditional_edges("agent", route_after_agent, ["tools", "finalize"])
    # After tools run, go back to the agent so it can read the results.
    graph.add_edge("tools", "agent")
    # After the answer is written, check its citations, then finish.
    graph.add_edge("finalize", "check_citations")
    graph.add_edge("check_citations", END)

    return graph.compile()
