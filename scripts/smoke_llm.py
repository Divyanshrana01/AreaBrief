"""Smoke test: the model must call a tool, use the result, then call it again.

Run: uv run --env-file .env python scripts/smoke_llm.py
"""

# LangChain pieces: a user message, and a way to turn a function into a tool.
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

# Our own model settings, so every part of the project uses the same model.
from areabrief.llm import MODEL, get_llm

# The question needs two additions, one after the other.
QUESTION = (
    "Use the add tool to add 1234 and 5678. "
    "Then use it again to add 9999 to that result. Tell me the final number."
)
# The correct final answer, used to check the model.
EXPECTED = "16911"
# Safety limit, so the loop can never run forever.
MAX_TURNS = 5


# The tool the model is allowed to use. "@tool" tells the model its name and inputs.
@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def main() -> None:
    # Get the model and tell it that the "add" tool exists.
    llm = get_llm().bind_tools([add])
    # The chat history. It starts with only our question.
    messages = [HumanMessage(QUESTION)]
    # Counts how many times the model stopped to ask for a tool.
    tool_turns = 0

    # Keep talking to the model until it gives a final answer.
    for turn in range(1, MAX_TURNS + 1):
        # Send the whole history, then save the model's reply in it.
        reply = llm.invoke(messages)
        messages.append(reply)

        # Some models also send their "thinking". Note whether it is there.
        reasoning = reply.additional_kwargs.get("reasoning_content")
        print(f"turn {turn}: reasoning_content={'yes' if reasoning else 'no'}")

        # Stop with an error if the model sent a broken tool request.
        if reply.invalid_tool_calls:
            raise SystemExit(f"FAIL: malformed tool call: {reply.invalid_tool_calls}")
        # No tool request means this is the final answer, so leave the loop.
        if not reply.tool_calls:
            break

        # The model wants a tool. Run it and put the result in the history.
        tool_turns += 1
        for call in reply.tool_calls:
            result = add.invoke(call)
            print(f"  add({call['args']}) -> {result.content}")
            messages.append(result)

    # Show the final answer.
    answer = reply.text
    print(f"model: {MODEL}\nanswer: {answer}")

    # Check 1: the model used the tool twice, one after the other.
    if tool_turns < 2:
        raise SystemExit(f"FAIL: expected 2 sequential tool turns, got {tool_turns}")
    # Check 2: the answer is right. Commas are removed so "16,911" also counts.
    if EXPECTED not in answer.replace(",", ""):
        raise SystemExit(f"FAIL: expected {EXPECTED} in the answer")
    print("PASS")


# Run main() only when this file is started directly.
if __name__ == "__main__":
    main()
