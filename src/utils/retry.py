"""
Shared retry logic for OpenAI-compatible API calls (IDA backend).

IDA occasionally returns a transient InternalServerError (503-style) when a
model is cold-starting, and the exact same generic error type/status for a
genuinely wrong model name ("not found"). These look identical by exception
type alone -- only the message distinguishes a worth-retrying cold-start from
a permanent misconfiguration that will never succeed no matter how many times
it's retried. Used by both generation (src/generation/generator.py) and
reranking (src/llms/llm_client.py), which independently hit the same
unhandled-transient-error bug.
"""

import time
from typing import Callable, TypeVar

from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

RETRYABLE_EXCEPTIONS = (InternalServerError, APIConnectionError, APITimeoutError, RateLimitError)
DEFAULT_MAX_RETRIES = 5
DEFAULT_RETRY_WAIT_SECONDS = 30.0

# Messages that mean "this will never succeed," even though the exception
# type looks like a transient one (e.g. a bad --gen_model/--llm_model value
# returns the same InternalServerError as a cold-starting model).
_NON_RETRYABLE_MESSAGE_MARKERS = ("not found", "404")

T = TypeVar("T")


def is_retryable_error(exc: Exception) -> bool:
    if not isinstance(exc, RETRYABLE_EXCEPTIONS):
        return False

    message = str(exc).lower()
    if any(marker in message for marker in _NON_RETRYABLE_MESSAGE_MARKERS):
        return False

    return True


def call_with_retry(
    fn: Callable[[], T],
    call_tag: str = "",
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_wait_seconds: float = DEFAULT_RETRY_WAIT_SECONDS,
) -> T:
    """
    Call fn() with retry on transient IDA errors (cold-start, rate limit,
    connection hiccups) with a fixed backoff before giving up. Fails fast
    (no retry) on non-transient errors, e.g. a genuinely wrong model name.
    """
    attempt = 0

    while True:
        try:
            return fn()
        except RETRYABLE_EXCEPTIONS as e:
            if not is_retryable_error(e) or attempt >= max_retries:
                raise

            attempt += 1
            print(
                f"[retry] transient error on '{call_tag}' call "
                f"(attempt {attempt}/{max_retries}): {repr(e)}. "
                f"Retrying in {retry_wait_seconds:.0f}s...",
                flush=True,
            )
            time.sleep(retry_wait_seconds)
