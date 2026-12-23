# httpx makes web requests, logging records each retry, time lets us wait.
import logging
import time

import httpx

# A logger named after this file, so retry messages show where they came from.
logger = logging.getLogger(__name__)

# How many extra tries we make after the first one fails.
MAX_RETRIES = 3
# How long to wait for a reply before giving up on that one try.
TIMEOUT_SECONDS = 10


# Is this failure worth trying again? Yes for "too many requests" (429)
# and server problems (500 and up). These usually fix themselves soon.
def _worth_retrying(status_code: int) -> bool:
    return status_code == 429 or status_code >= 500


# Fetch a URL and return its JSON.
# Short failures are retried, waiting longer each time: 1s, then 2s, then 4s.
def get_json(url: str) -> dict:
    for attempt in range(MAX_RETRIES + 1):
        # Make the request. A timeout or lost connection counts as a short failure.
        try:
            reply = httpx.get(url, timeout=TIMEOUT_SECONDS)
        except httpx.TransportError as error:
            problem = f"network error: {error}"
        else:
            # Success (any 2xx): hand back the JSON.
            if reply.is_success:
                return reply.json()
            # Errors like 404 will not fix themselves, so fail right away.
            if not _worth_retrying(reply.status_code):
                reply.raise_for_status()
            problem = f"status {reply.status_code}"

        # No tries left: stop here instead of waiting for nothing.
        if attempt == MAX_RETRIES:
            break

        # Wait longer after each failure, and write down that we are retrying.
        wait = 2**attempt
        logger.warning(
            "retry %d of %d for %s after %s, waiting %ds",
            attempt + 1, MAX_RETRIES, url, problem, wait,
        )
        time.sleep(wait)

    # Every try failed. Raise an error the calling tool can turn into a ToolError.
    raise RuntimeError(f"gave up after {MAX_RETRIES + 1} tries: {url} ({problem})")
