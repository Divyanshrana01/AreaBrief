# These run one AI call in the background, so we can stop waiting for it.
import contextvars
import threading
from concurrent.futures import Future
from typing import Any

# httpx is the web client type the eval runner can pass in, openai has the errors.
import httpx
import openai

# The LangChain class that talks to OpenAI's models.
from langchain_openai import ChatOpenAI

# The one model the whole project uses, so the website runs exactly what was tested.
# It only allows its default temperature, so answers vary a little between runs.
MODEL = "gpt-6-luna"
# Give up after this long without hearing anything. A normal call takes a few seconds.
# Without it the client waits for ever, so one lost reply would freeze a question.
TIMEOUT_SECONDS = 30
# Give up on one address after this long. OpenAI has several, and the client tries them one after another.
CONNECT_SECONDS = 5
# Give up on the whole call after this long, retries included. The two limits above start again
# at every address, retry and piece of a reply, so they cannot promise this by themselves.
LONGEST_CALL_S = 45


# The normal chat model, with a limit on the whole call.
class TimedChat(ChatOpenAI):
    longest: float = LONGEST_CALL_S

    # LangChain sends every call through here. The call runs in its own thread and we wait only so long.
    # shortcut: a call we gave up on ends by itself later, and OpenAI may still charge for it.
    def _generate(self, *args: Any, **settings: Any) -> Any:
        reply: Future = Future()

        def call() -> None:
            try:
                reply.set_result(super(TimedChat, self)._generate(*args, **settings))
            # Whatever went wrong is raised again below, where the caller can see it.
            except BaseException as error:  # noqa: BLE001
                reply.set_exception(error)

        # The copied context keeps this call inside the right LangSmith trace.
        threading.Thread(target=contextvars.copy_context().run, args=(call,), daemon=True).start()
        try:
            return reply.result(self.longest)
        except TimeoutError:
            raise openai.APITimeoutError(httpx.Request("POST", "https://api.openai.com")) from None


# Every part of the project gets its model from here, so settings stay the same.
# max_retries: the eval runner sets 0, so it can count rate limits itself.
# longest: the eval runner allows more, because it waits out rate limits inside a call.
def get_llm(max_retries: int = 2, http_client: httpx.Client | None = None,
            longest: float = LONGEST_CALL_S) -> ChatOpenAI:
    """Return the chat model. ChatOpenAI reads OPENAI_API_KEY from the environment."""
    return TimedChat(model=MODEL, max_retries=max_retries, http_client=http_client, longest=longest,
                     timeout=openai.Timeout(TIMEOUT_SECONDS, connect=CONNECT_SECONDS))
