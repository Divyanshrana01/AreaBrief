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

from areabrief import limits

# The one model the whole project uses, so the website runs exactly what was tested.
# It only allows its default temperature, so answers vary a little between runs.
MODEL = "gpt-6-luna"
# What it costs in US dollars, for each token we send and each token it writes. Checked 2026-12-31.
# Most saved test results count with these two prices only, so old and new runs can be compared.
INPUT_PRICE = 0.10 / 1_000_000
OUTPUT_PRICE = 0.50 / 1_000_000
# OpenAI keeps the text of a call for 30 minutes. If the next call begins with the same text, that part costs a tenth.
# Storing it costs a quarter more than the normal price.
READ_AGAIN_PRICE = 0.1 * INPUT_PRICE
STORE_PRICE = 1.25 * INPUT_PRICE
# How long an answer usually is, in tokens. Most are shorter.
USUAL_ANSWER = 1000
# Give up after this long without hearing anything. A normal call takes a few seconds.
# Without it the client waits for ever, so one lost reply would freeze a question.
TIMEOUT_SECONDS = 30
# Give up on one address after this long. OpenAI has several, and the client tries them one after another.
CONNECT_SECONDS = 5
# Give up on the whole call after this long, retries included. The two limits above start again
# at every address, retry and piece of a reply, so they cannot promise this by themselves.
LONGEST_CALL_S = 45


# What one answer really cost.
def price_of(used: dict[str, Any]) -> float:
    parts = used.get("input_token_details") or {}
    again, stored = parts.get("cache_read") or 0, parts.get("cache_creation") or 0
    return ((used.get("input_tokens", 0) - again - stored) * INPUT_PRICE + again * READ_AGAIN_PRICE + stored * STORE_PRICE
            + used.get("output_tokens", 0) * OUTPUT_PRICE)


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

        # On the website, set money aside before the call, so many visitors at once cannot spend more than the day has.
        # Four letters are about one token, and perhaps all of them are new to OpenAI.
        aside = len(str((args, settings))) / 4 * STORE_PRICE + USUAL_ANSWER * OUTPUT_PRICE
        limits.take("dollars", aside)
        price = 0.0  # a call that fails costs nothing
        # The copied context keeps this call inside the right LangSmith trace.
        threading.Thread(target=contextvars.copy_context().run, args=(call,), daemon=True).start()
        try:
            answer = reply.result(self.longest)
            price = price_of(answer.generations[0].message.usage_metadata or {})
            return answer
        except TimeoutError:
            price = aside
            raise openai.APITimeoutError(httpx.Request("POST", "https://api.openai.com")) from None
        finally:
            limits.settle("dollars", price - aside)


# Every part of the project gets its model from here, so settings stay the same.
# max_retries: the eval runner sets 0, so it can count rate limits itself.
# longest: the eval runner allows more, because it waits out rate limits inside a call.
def get_llm(max_retries: int = 2, http_client: httpx.Client | None = None,
            longest: float = LONGEST_CALL_S) -> ChatOpenAI:
    """Return the chat model. ChatOpenAI reads OPENAI_API_KEY from the environment."""
    return TimedChat(model=MODEL, max_retries=max_retries, http_client=http_client, longest=longest,
                     timeout=openai.Timeout(TIMEOUT_SECONDS, connect=CONNECT_SECONDS))
