# Keeps one visitor, or one busy day, from using up the money for the AI and the free web searches.
# Only the website counts. Test runs and scripts have no visitor, so nothing here stops them.
import datetime
import ipaddress
import logging
import os
import threading
from collections import defaultdict
from contextvars import ContextVar

import openai
import redis

from areabrief.cache import client

logger = logging.getLogger(__name__)

# What all visitors together may use in one day: dollars for the AI, web searches, of which 1,000 a month are free, and pages
# that we open on the websites of letting agents, so that nobody can use us to flood them.
A_DAY = {"dollars": float(os.environ.get("AI_DOLLARS_A_DAY") or 0.50), "searches": 100, "pages": 500}
NAMES = {"dollars": "AI answers", "searches": "web searches", "pages": "pages of letting agents"}
# One visitor may use this part of it.
# shortcut: people who share one internet address, like a student house, count as one visitor. Accounts would tell them apart.
ONE_VISITOR = 1 / 5
DAY_SECONDS = 24 * 60 * 60

# Who the work is for. The website sets it for each request, and it stays empty everywhere else.
VISITOR: ContextVar[str] = ContextVar("visitor", default="")

# The counts when there is no Redis. They are lost when the program stops.
_here: dict[str, float] = defaultdict(float)
_lock = threading.Lock()


# Too much was used today, with words for the visitor. It is both of these errors, because each part of the app
# already knows how to go on after one of them.
class LimitReached(openai.OpenAIError, RuntimeError):
    pass


# The name we count a visitor under. One home has countless IPv6 addresses, and their first half is the same.
def visitor_of(address: str) -> str:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return address
    if ip.version == 4:
        return address
    return str(ip.ipv4_mapped or ipaddress.ip_network((address, 64), strict=False))


# Add to a count and get the new total. This is one step, so visitors who come at the same moment are all counted.
def _add(name: str, amount: float) -> float:
    if url := os.environ.get("REDIS_URL"):
        try:
            with client(url).pipeline() as steps:
                return float(steps.incrbyfloat(name, amount).expire(name, DAY_SECONDS).execute()[0])
        except redis.RedisError as error:
            logger.warning("counting in memory, because Redis is not there: %s", error)
    with _lock:
        _here[name] += amount
        return _here[name]


# The counts that a piece of work goes into: the visitor's own first, then the one for everybody.
def _counts(what: str) -> list[str]:
    today = f"{what}:{datetime.datetime.now(datetime.UTC).date()}"
    return [f"{today}:{VISITOR.get()}", today] if VISITOR.get() else []


# Set aside what a piece of work will probably use. Raises LimitReached if today has not enough left.
def take(what: str, amount: float) -> None:
    for name, part, words in zip(_counts(what), (ONE_VISITOR, 1), ("You have used your part of today's {}.", "Today's {} are used up."), strict=False):
        if _add(name, amount) > A_DAY[what] * part:
            raise LimitReached(words.format(NAMES[what]) + " The map still works. Come back tomorrow.")


# Correct it when the real amount is known.
def settle(what: str, difference: float) -> None:
    for name in _counts(what):
        _add(name, difference)
