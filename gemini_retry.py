"""Retry helpers for transient Gemini server errors."""

import logging
import time
from collections.abc import Callable
from typing import TypeVar

from google.genai import errors as genai_errors


_RETRY_DELAYS_SECONDS = (2, 4, 8)
_T = TypeVar("_T")


def retry_gemini_request(
    request: Callable[[], _T],
    *,
    logger: logging.Logger,
    operation: str,
) -> _T:
    """Retry Gemini 5xx errors up to three times with 2, 4, and 8 second waits."""
    retries = 0
    while True:
        try:
            return request()
        except genai_errors.APIError as error:
            status_code = getattr(error, "code", None)
            if (
                not isinstance(status_code, int)
                or not 500 <= status_code <= 599
                or retries == len(_RETRY_DELAYS_SECONDS)
            ):
                raise

            delay = _RETRY_DELAYS_SECONDS[retries]
            retries += 1
            logger.warning(
                "Gemini %s received transient HTTP %s; retry %s/%s in %s seconds.",
                operation,
                status_code,
                retries,
                len(_RETRY_DELAYS_SECONDS),
                delay,
            )
            time.sleep(delay)
