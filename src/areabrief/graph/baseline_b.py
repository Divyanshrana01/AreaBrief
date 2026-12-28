# Baseline B: a fixed pipeline. It runs every tool with default settings, whatever the
# question, then makes one LLM call to write the answer. The code decides, not the LLM.
import re
from typing import TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from areabrief.graph.briefing import evidence_from, write_briefing
from areabrief.schemas import Briefing
from areabrief.toollog import ToolLog

# The shape of a full UK postcode: "CH1 2HU", with or without spaces, any case.
# The last two letters are never C, I, K, M, O or V, so "the M6 5km away" is not read as a postcode.
POSTCODE = re.compile(r"\b([A-Z]{1,2}\d[A-Z\d]?)\s*(\d[ABD-HJLNP-UW-Z]{2})\b", re.IGNORECASE)


# What one run carries from start to end.
class State(TypedDict, total=False):
    question: str
    postcodes: list[str]
    briefing: Briefing
    usage: dict[str, int]


# Find every postcode in the text, tidied to "CH1 2HU", without repeats.
def find_postcodes(text: str) -> list[str]:
    found = [f"{start} {end}".upper() for start, end in POSTCODE.findall(text)]
    return list(dict.fromkeys(found))


# Run all six tools for each postcode. The log keeps the results.
def run_all_tools(postcodes: list[str], log: ToolLog) -> None:
    for postcode in postcodes:
        place = log.run("lookup_postcode", {"postcode": postcode})
        # The sector is the postcode without its last two letters: "CH1 2".
        log.run("get_sale_prices", {"postcode_sector": postcode[:-2]})
        # The other tools need coordinates, so skip them if the lookup failed.
        if not place.ok:
            continue
        point = {"easting": place.result["easting"], "northing": place.result["northing"]}
        log.run("get_crime", {"lat": place.result["lat"], "lon": place.result["lon"]})
        log.run("get_collisions", point)
        log.run("nearest_stations", point)
        log.run("nearby_groceries", point)


def build_graph(llm: ChatOpenAI, log: ToolLog):
    def find(state: State) -> State:
        return {"postcodes": find_postcodes(state["question"])}

    def run_tools(state: State) -> State:
        run_all_tools(state["postcodes"], log)
        return {}

    # Give the LLM every result and let it write the answer.
    def write(state: State) -> State:
        evidence = evidence_from(
            log, "No tools were run, because no full postcode was found in the question."
        )
        briefing, usage = write_briefing(llm, state["question"], evidence)
        return {"briefing": briefing, "usage": usage}

    graph = StateGraph(State)
    graph.add_node("find_postcodes", find)
    graph.add_node("run_tools", run_tools)
    graph.add_node("write", write)
    graph.add_edge(START, "find_postcodes")
    graph.add_edge("find_postcodes", "run_tools")
    graph.add_edge("run_tools", "write")
    graph.add_edge("write", END)
    return graph.compile()
