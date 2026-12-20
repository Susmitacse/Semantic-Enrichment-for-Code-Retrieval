"""
Retry logic for calls to an OpenAI-compatible server (the vllm backend).

A server can return a transient InternalServerError (503-style) while a model
is starting, and the same error type for a model name that does not exist
("not found"). Only the message tells them apart, so "not found" / 404 errors
fail at once and the others are retried with a fixed backoff. Used by
annotation (src/generation/generator.py) and reranking (src/llms/llm_client.py).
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
    Call fn() with retry on transient server errors (cold start, rate limit,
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
