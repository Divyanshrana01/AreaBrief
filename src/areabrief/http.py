# httpx makes web requests, logging records each retry, time lets us wait.
# gzip and json read the saved replies used in replay mode.
import gzip
import json
import logging
import os
import re
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit

import httpx

# A logger named after this file, so retry messages show where they came from.
logger = logging.getLogger(__name__)

# How many extra tries we make after the first one fails.
MAX_RETRIES = 3
# How long to wait for a reply before giving up on that one try.
TIMEOUT_SECONDS = 10
# How long we leave a service alone after it gave no answer at all.
REST_SECONDS = 30
# The services that are left alone now, each with the time when it gets a new chance.
silent_until: dict[str, float] = {}
# Keeps its connections open. One search makes many small look-ups, and a new connection for each takes three times as long.
client = httpx.Client()


# Stop at once if this service gave no answer a moment ago. One search makes many look-ups, and each would wait just as long.
def check_not_silent(url: str) -> None:
    host = urlsplit(url).netloc
    if time.monotonic() < silent_until.get(host, 0):
        raise RuntimeError(f"{host} did not answer a moment ago")


# Remember that this service gave no answer.
def was_silent(url: str) -> None:
    silent_until[urlsplit(url).netloc] = time.monotonic() + REST_SECONDS


# Is this failure worth trying again? Yes for "too many requests" (429)
# and server problems (500 and up). These usually fix themselves soon.
def _worth_retrying(status_code: int) -> bool:
    return status_code == 429 or status_code >= 500


# Where the saved copy of one URL's reply lives.
# Spaces and case are ignored, so "ch12hu" and "CH1 2HU" find the same file.
def fixture_path(url: str, folder: str) -> Path:
    name = unquote(url).split("://", 1)[1].replace(" ", "").lower()
    return Path(folder) / (re.sub(r"[^a-z0-9.-]+", "_", name) + ".json.gz")


# Replay mode: answer from the saved file, never from the internet.
def _replay(url: str, folder: str) -> dict:
    path = fixture_path(url, folder)
    if not path.exists():
        raise RuntimeError(f"no recorded reply for {url}")
    saved = json.loads(gzip.decompress(path.read_bytes()))
    if saved["status"] != 200:
        raise RuntimeError(f"status {saved['status']} for url {url}")
    return saved["body"]


# Fetch a URL and return its JSON.
# If REPLAY_DIR is set, the reply comes from the saved files instead.
# Short failures are retried, waiting longer each time: 1s, then 2s, then 4s.
def get_json(url: str) -> dict:
    folder = os.environ.get("REPLAY_DIR")
    if folder:
        return _replay(url, folder)

    check_not_silent(url)
    for attempt in range(MAX_RETRIES + 1):
        # Make the request. A timeout or lost connection counts as a short failure.
        reply = None
        try:
            reply = client.get(url, timeout=TIMEOUT_SECONDS)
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

    # A bad answer to this address says nothing about the others, but no answer does.
    if reply is None:
        was_silent(url)
    # Every try failed. Raise an error the calling tool can turn into a ToolError.
    raise RuntimeError(f"gave up after {MAX_RETRIES + 1} tries: {url} ({problem})")


# Fetch a web page and return its text. It is tried only once, because a search opens many pages and can do without one of them.
def get_page(url: str) -> str:
    folder = os.environ.get("REPLAY_DIR")
    if folder:
        return _replay(url, folder)

    check_not_silent(url)
    try:
        reply = httpx.get(url, timeout=TIMEOUT_SECONDS, follow_redirects=True, headers={"User-Agent": "generic-client/1.0"})
    except httpx.TransportError as error:
        was_silent(url)
        raise RuntimeError(f"network error: {error}") from None
    if not reply.is_success:
        raise RuntimeError(f"status {reply.status_code} for {url}")
    return reply.text
