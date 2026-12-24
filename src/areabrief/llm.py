# httpx is the web client type the eval runner can pass in.
import httpx

# The LangChain class that talks to models hosted on Groq.
from langchain_groq import ChatGroq

# The one model the whole project uses.
MODEL = "openai/gpt-oss-120b"
# Low randomness so eval runs are as repeatable as the hosted model allows.
TEMPERATURE = 0.0


# Every part of the project gets its model from here, so settings stay the same.
# max_retries: the eval runner sets 0, so it can count rate limits itself.
def get_llm(max_retries: int = 2, http_client: httpx.Client | None = None) -> ChatGroq:
    """Return the chat model. ChatGroq reads GROQ_API_KEY from the environment."""
    return ChatGroq(model=MODEL, temperature=TEMPERATURE, max_retries=max_retries,
                    http_client=http_client)
