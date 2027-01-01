# Tests for the agent, with a fake LLM and a fake tool, so nothing calls OpenAI.
from datetime import date
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langsmith import Client, tracing_context
from pydantic import BaseModel

from areabrief.graph import agent
from areabrief.graph.agent import MAX_STEPS, route_after_agent, year_note
from areabrief.schemas import FieldBriefing, FieldFinding, ToolError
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
        self.seen = []  # the chat it was shown each time

    def bind_tools(self, tools):
        self.offered = [tool.__name__ for tool in tools]
        return self

    def invoke(self, messages):
        self.seen.append(messages)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        # A real LLM sends a new message each time, so give each copy no id.
        return reply.model_copy(update={"id": None})


def build_graph(*replies, log=None):
    return agent.build_graph(FakeLLM(*replies), log or ToolLog({"lookup_postcode": lookup_postcode}))


# Swap the real answer writer for one that cites the first tool call.
def fake_writer(llm, question, evidence, **settings):
    finding = FieldFinding(claim="Easting", value=340000, call_id="c1", source="s", field="easting")
    briefing = FieldBriefing(question=question, postcodes=[], findings=[finding], summary=evidence, caveats=[])
    return briefing, {"llm_calls": 1, "input_tokens": 10, "output_tokens": 5}


# The graph should have exactly the six planned nodes, plus LangGraph's start and end.
def test_graph_has_planned_nodes():
    nodes = set(build_graph(AIMessage(content="done")).get_graph().nodes)
    assert nodes == {"__start__", "read_postcodes", "agent", "tools", "finalize", "check_citations", "block", "__end__"}


# The graph should have exactly these connections.
def test_graph_has_planned_edges():
    edges = {(e.source, e.target) for e in build_graph(AIMessage(content="done")).get_graph().edges}
    assert edges == {
        ("__start__", "read_postcodes"),
        ("read_postcodes", "tools"),
        ("read_postcodes", "agent"),
        ("agent", "tools"),
        ("agent", "finalize"),
        ("tools", "agent"),
        ("finalize", "check_citations"),
        ("check_citations", "__end__"),
        ("check_citations", "finalize"),
        ("check_citations", "block"),
        ("block", "__end__"),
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


# Code looks up every postcode in the question first, so the LLM's first turn already has the results.
def test_postcodes_are_looked_up_before_the_llm(monkeypatch):
    monkeypatch.setattr(agent, "write_briefing", fake_writer)
    llm, log = FakeLLM(AIMessage(content="done")), ToolLog({"lookup_postcode": lookup_postcode})
    state = agent.build_graph(llm, log).invoke({"question": "Compare ch12hu, M1 1AE and CH1 2HU"})
    assert [(call.tool, call.args) for call in log.calls] == [
        ("lookup_postcode", {"postcode": "CH1 2HU"}), ("lookup_postcode", {"postcode": "M1 1AE"})]
    results = [message for message in llm.seen[0] if isinstance(message, ToolMessage)]
    assert ['"easting":340000' in message.content for message in results] == [True, True]
    # One call to choose and one to write. Before, the look-up itself cost a call too.
    assert state["usage"]["llm_calls"] == 2


# A question that names a university or a stop also needs that distance. Code asks for it, for each postcode. The LLM sees the
# result, but is not offered the look-up, so nothing changes for all other questions.
def test_distances_are_looked_up_before_the_llm(monkeypatch):
    monkeypatch.setattr(agent, "write_briefing", fake_writer)
    monkeypatch.setattr(agent, "distance_to", lambda postcode, place: Found(easting=len(place)))
    llm, log = FakeLLM(AIMessage(content="done")), ToolLog({"lookup_postcode": lookup_postcode})
    agent.build_graph(llm, log).invoke({"question": "Is CH1 2HU or M1 1AE closer to the University of Chester?"})
    assert [(call.tool, call.args) for call in log.calls][2:] == [
        ("distance_to", {"postcode": code, "place": "University of Chester"}) for code in ("CH1 2HU", "M1 1AE")]
    assert all(call.ok for call in log.calls)
    assert len([message for message in llm.seen[0] if isinstance(message, ToolMessage)]) == 4
    assert llm.offered == ["lookup_postcode"]


# With no postcode there is nothing to look up, so the LLM goes first and sees only the question.
def test_no_postcode_goes_straight_to_the_llm(monkeypatch):
    monkeypatch.setattr(agent, "write_briefing", fake_writer)
    llm, log = FakeLLM(AIMessage(content="done")), ToolLog({"lookup_postcode": lookup_postcode})
    agent.build_graph(llm, log).invoke({"question": "Prices in CH1?"})
    assert log.calls == []
    assert [message.content for message in llm.seen[0][1:]] == ["Prices in CH1?"]


# "Last year" depends on the day. The LLM may not know the date, so code tells it, and only if the question has such words.
@pytest.mark.parametrize("asked", ["What did flats sell for near L1 8JQ last year", "crashes in the last 3 years", "this year?",
                                   "prices over the last couple of years", "two years ago", "How were the past few years?"])
def test_the_year_is_told(asked):
    note = year_note(asked, date(2027, 1, 1))
    assert "2027" in note and "last year was 2026" in note and "2021 to 2025" in note


@pytest.mark.parametrize("asked", ["Prices in 2024 near CH1 2HU", "crimes in the last 12 months", "near the last one, yearly rent",
                                   "What was the latest year when the median price was below £260,000?"])
def test_the_year_is_not_told_without_need(asked):
    assert year_note(asked, date(2027, 1, 1)) == ""


# Both steps of the LLM get to know the year, and an honest "we have nothing for last year" is no invented number.
def test_an_honest_answer_about_last_year(monkeypatch):
    last_year = date.today().year - 1
    honest, asked = answer(340000, f"We have no records for {last_year}. It was 340000 before."), []

    def writer(llm, question, evidence, **settings):
        asked.append(question)
        return honest, {"llm_calls": 1, "input_tokens": 10, "output_tokens": 5}

    monkeypatch.setattr(agent, "write_briefing", writer)
    llm, log = FakeLLM(AIMessage(content="done")), ToolLog({"lookup_postcode": lookup_postcode})
    state = agent.build_graph(llm, log).invoke({"question": "Prices near CH1 2HU last year?"})
    assert state["briefing"].summary == honest.summary and not state.get("blocked")
    assert len(asked) == 1 and all(f"last year was {last_year}" in text for text in (asked[0], llm.seen[0][1].content))


# A full run: ask for a tool, read it, say done, write the answer, check it.
def test_full_run(monkeypatch):
    monkeypatch.setattr(agent, "write_briefing", fake_writer)
    state = build_graph(tool_call_reply(), AIMessage(content="done")).invoke({"question": "Where is it?"})
    assert state["steps"] == 2
    assert state["usage"] == {"llm_calls": 3, "input_tokens": 10, "output_tokens": 5, "cached_tokens": 0}
    assert '"call_id": "c1"' in state["briefing"].summary
    assert [check.passed for check in state["citations"]] == [True]


# An LLM that never stops asking is cut off at the step limit.
def test_runaway_is_stopped(monkeypatch):
    monkeypatch.setattr(agent, "write_briefing", fake_writer)
    log = ToolLog({"lookup_postcode": lookup_postcode})
    state = build_graph(tool_call_reply(), log=log).invoke({"question": "q"})
    assert state["steps"] == MAX_STEPS
    assert len(log.calls) == MAX_STEPS - 1


# An answer with one figure. The value 340000 is real, anything else is invented.
def answer(value=None, summary="Here is the answer.", call_id="c1", **more):
    findings = [] if value is None else [
        FieldFinding(claim="Easting", value=value, call_id=call_id, source="s", field="easting")]
    return FieldBriefing(question="q", postcodes=[], findings=findings, summary=summary, caveats=[], **more)


# Run the agent with prepared answers. Returns the final state and what the writer was shown each time.
def run_with(monkeypatch, *answers, question="Where is CH1 2HU?", log=None):
    waiting, shown = list(answers), []

    def writer(llm, question, evidence, **settings):
        shown.append(evidence)
        return waiting.pop(0), {"llm_calls": 1, "input_tokens": 10, "output_tokens": 5}

    monkeypatch.setattr(agent, "write_briefing", writer)
    # Code looks up the postcode in the question, so the LLM only has to say it is done.
    return build_graph(AIMessage(content="done"), log=log).invoke({"question": question}), shown


# A proven answer goes straight through, with no second try.
def test_proven_answer_is_not_rewritten(monkeypatch):
    state, shown = run_with(monkeypatch, answer(340000))
    assert state["briefing"].findings[0].value == 340000
    assert len(shown) == 1


# A bad figure gets one more try, and the writer is told what was wrong.
def test_bad_figure_is_fixed_on_second_try(monkeypatch):
    state, shown = run_with(monkeypatch, answer(999), answer(340000))
    assert state["briefing"].findings[0].value == 340000
    assert [check.passed for check in state["citations"]] == [True]
    assert "not 999" in shown[1] and "not 999" not in shown[0]
    # Both tries are counted, so the cost is honest.
    assert state["usage"]["input_tokens"] == 20


# Two bad tries: the reader sees a plain message and no trace of the figure.
def test_bad_figure_twice_is_blocked(monkeypatch):
    state, shown = run_with(monkeypatch, answer(999, "It is 999."), answer(999, "It is 999."))
    assert len(shown) == 2
    assert "could not prove" in state["briefing"].summary
    assert "999" not in state["briefing"].model_dump_json()
    assert state["citations"] == []


# No look-up ran, so an invented figure is blocked wherever it hides.
@pytest.mark.parametrize("invented", [
    answer(250000, "Prices rose."),
    answer(summary="The average price is £250,000."),
    answer(summary="The average price is 250k."),
    answer(clarification="Prices are 250000. Which postcode?"),
    answer(refused=True, refusal_reason="Prices are 250000."),
    answer().model_copy(update={"caveats": ["Prices are 250000."]}),
])
def test_no_look_up_means_no_figures(monkeypatch, invented):
    state, _ = run_with(monkeypatch, invented, invented, question="What are prices like in CH1?")
    assert "250" not in state["briefing"].model_dump_json()
    assert "full postcode" in state["briefing"].clarification


# Every look-up failed and the writer invents: say the look-ups failed, do not ask for a postcode we have.
def test_failed_look_up_means_no_figures(monkeypatch):
    log = ToolLog({"lookup_postcode": lambda postcode: ToolError(error="status 429")})
    state, _ = run_with(monkeypatch, answer(summary="It is 999."), answer(summary="It is 999."), log=log)
    assert "look-ups" in state["briefing"].summary
    assert state["briefing"].clarification is None


# Honest answers with no look-up must not be blocked: numbers from the question, the error, or a postcode are fine.
def test_honest_answers_without_evidence_pass(monkeypatch):
    honest = answer(summary="We have no forecast for 2030.", clarification="Give a full postcode, like CH1 2HU.")
    state, shown = run_with(monkeypatch, honest, question="Prices in CH1 in 2030?")
    assert state["briefing"] == honest and len(shown) == 1

    log = ToolLog({"lookup_postcode": lambda postcode: ToolError(error="status 429")})
    failed = answer(summary="The look-up failed (status 429).")
    state, shown = run_with(monkeypatch, failed, log=log)
    assert state["briefing"] == failed and len(shown) == 1


# No look-up, no postcode, and the answer does not ask for one: the reader must still be told what we need.
def test_missing_postcode_is_always_asked_for(monkeypatch):
    vague = answer(summary="No sale price data was retrieved.")
    state, shown = run_with(monkeypatch, vague, vague, question="What are prices like in CH1?")
    assert "ask for a full postcode" in shown[1]
    assert "full postcode" in state["briefing"].clarification

    # A refusal needs no postcode, so it is left alone.
    refusal = answer(refused=True, refusal_reason="We do not have Ofsted ratings.")
    state, shown = run_with(monkeypatch, refusal, question="Best schools in Chester?")
    assert state["briefing"] == refusal and len(shown) == 1


# A right finding with a wrong number in the summary is still blocked.
def test_wrong_number_in_summary_is_blocked(monkeypatch):
    wrong = answer(340000, "It is 350000.")
    state, shown = run_with(monkeypatch, wrong, wrong)
    assert "350000" in shown[1]
    assert "could not prove" in state["briefing"].summary
    assert "350000" not in state["briefing"].model_dump_json()


# With tracing on, each look-up is its own step inside the agent's trace, and a failed one is marked.
# The LangSmith client is a fake, so nothing is sent.
def test_look_ups_are_traced(monkeypatch):
    client = MagicMock(spec=Client)
    log = ToolLog({"lookup_postcode": lambda postcode: ToolError(error="status 429")})
    with tracing_context(enabled=True, client=client):
        run_with(monkeypatch, answer(summary="The look-up failed."), log=log)
    [step] = [call.kwargs for call in client.create_run.call_args_list if call.kwargs["name"] == "lookup_postcode"]
    assert (step["run_type"], step["inputs"]) == ("tool", {"postcode": "CH1 2HU"})
    assert step["parent_run_id"]
    errors = [call.kwargs.get("error") for call in client.update_run.call_args_list]
    assert "status 429" in errors


# One real place and one postcode that does not exist. The shops look-up for the real one works.
def run_with_one_bad_postcode(monkeypatch, *answers, good_postcode=True):
    def look_up(postcode):
        return Found() if good_postcode and postcode == "CH1 2HU" else ToolError(error="status 404")

    waiting, shown = list(answers), []

    def writer(llm, question, evidence, **settings):
        shown.append(evidence)
        return waiting.pop(0), {"llm_calls": 1, "input_tokens": 10, "output_tokens": 5}

    monkeypatch.setattr(agent, "write_briefing", writer)
    log = ToolLog({"lookup_postcode": look_up, "nearby_groceries": lambda: Found()})
    shops = AIMessage(content="", tool_calls=[{"name": "nearby_groceries", "args": {}, "id": "t1"}])
    graph = build_graph(shops, AIMessage(content="done"), log=log)
    return graph.invoke({"question": "Shops near CH1 2HU and ZZ99 9ZZ?"}), shown


# Asking about the bad postcode must not hide what was found for the good one.
def test_bad_postcode_does_not_hide_the_good_one(monkeypatch):
    only_asks = answer(summary="", clarification="We could not find ZZ99 9ZZ.")
    full = answer(340000, "It is 340000. We could not find ZZ99 9ZZ.")
    state, shown = run_with_one_bad_postcode(monkeypatch, only_asks, full)
    assert "clarification" in shown[1]
    assert state["briefing"].findings[0].value == 340000

    # If it only asks again, the question is still useful, so show it instead of blocking.
    state, shown = run_with_one_bad_postcode(monkeypatch, only_asks, only_asks)
    assert len(shown) == 2 and not state.get("blocked")
    assert state["briefing"].clarification == "We could not find ZZ99 9ZZ."


# No postcode was real, so there is nothing to hide and asking is right the first time.
# Some look-ups work without a real postcode but come back empty, so they do not count.
def test_asking_is_fine_when_no_postcode_is_real(monkeypatch):
    only_asks = answer(summary="", clarification="We could not find them.")
    state, shown = run_with_one_bad_postcode(monkeypatch, only_asks, good_postcode=False)
    assert len(shown) == 1 and state["briefing"] == only_asks


# Tokens OpenAI read from its cache are counted for the choosing calls too, so the true cost can be worked out.
def test_cached_tokens_are_counted(monkeypatch):
    monkeypatch.setattr(agent, "write_briefing", fake_writer)
    done = AIMessage(content="done", usage_metadata={
        "input_tokens": 100, "output_tokens": 5, "total_tokens": 105, "input_token_details": {"cache_read": 80}})
    state = build_graph(done).invoke({"question": "Where is CH1 2HU?"})
    assert state["usage"]["cached_tokens"] == 80
