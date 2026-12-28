# httpx is the web client type the eval runner can pass in.
import httpx

# The LangChain class that talks to OpenAI's models.
from langchain_openai import ChatOpenAI

# The one model the whole project uses, so the website runs exactly what was tested.
# It only allows its default temperature, so answers vary a little between runs.
MODEL = "gpt-6-luna"
# Give up on one AI call after this long. A normal call takes a few seconds.
# Without it the client waits for ever, so one lost reply would freeze a question.
TIMEOUT_SECONDS = 30


# Every part of the project gets its model from here, so settings stay the same.
# max_retries: the eval runner sets 0, so it can count rate limits itself.
def get_llm(max_retries: int = 2, http_client: httpx.Client | None = None) -> ChatOpenAI:
    """Return the chat model. ChatOpenAI reads OPENAI_API_KEY from the environment."""
    return ChatOpenAI(model=MODEL, max_retries=max_retries, timeout=TIMEOUT_SECONDS,
                      http_client=http_client)
