from __future__ import annotations

import asyncio
import math
import random
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from calibrated_judge.backends.base import (
    BackendError,
    DailyQuotaExceededError,
    RateLimitExhaustedError,
)

_RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})
_CLOCK_EPS = 1e-12


class RateLimiter:
    """Async sliding-window RPM and hard RPD rate limiter with injectable clock/sleep."""

    def __init__(
        self,
        *,
        rpm: int | None = None,
        rpd: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        if rpm is not None and rpm < 1:
            raise ValueError(f"rpm must be >= 1 when set, got {rpm}.")
        if rpd is not None and rpd < 0:
            raise ValueError(f"rpd must be >= 0 when set, got {rpd}.")

        self.rpm = rpm
        self.rpd = rpd
        self._clock = clock
        self._sleep = sleep
        self._timestamps: deque[float] = deque()
        self._daily_count = 0
        self._lock = asyncio.Lock()

    @property
    def daily_count(self) -> int:
        """Return total number of requests admitted so far."""
        return self._daily_count

    @property
    def sleep(self) -> Callable[[float], Awaitable[Any]]:
        """Return the configured async sleep callable."""
        return self._sleep

    async def acquire(self) -> None:
        """Wait until one request slot is permitted under RPM/RPD limits."""
        async with self._lock:
            if self.rpd is not None and self._daily_count >= self.rpd:
                raise DailyQuotaExceededError(
                    f"Daily request cap reached ({self._daily_count}/{self.rpd})."
                )

            if self.rpm is not None:
                while True:
                    now = self._clock()
                    while self._timestamps and (now - self._timestamps[0]) >= (60.0 - _CLOCK_EPS):
                        self._timestamps.popleft()
                    if len(self._timestamps) < self.rpm:
                        break
                    wait_for = 60.0 - (now - self._timestamps[0])
                    if wait_for > 0.0:
                        await self._sleep(wait_for)

            self._daily_count += 1
            if self.rpm is not None:
                self._timestamps.append(self._clock())


def _parse_retry_after(header_value: str | None) -> float | None:
    if header_value is None:
        return None
    try:
        parsed = float(header_value.strip())
    except ValueError:
        return None
    if not math.isfinite(parsed) or parsed < 0.0:
        return None
    return parsed


def _compute_backoff_delay(
    attempt: int,
    base_delay: float,
    max_delay: float,
    jitter_fn: Callable[[int], float] | None,
) -> float:
    jitter = (
        jitter_fn(attempt)
        if jitter_fn is not None
        else random.uniform(0.0, 0.25 * base_delay)
    )
    return min(max_delay, base_delay * (2 ** attempt)) + max(0.0, jitter)


def _body_snippet(response: httpx.Response, limit: int = 300) -> str:
    text = response.text.strip()
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


async def request_with_retries(
    client: httpx.AsyncClient,
    url: str,
    *,
    rate_limiter: RateLimiter | None = None,
    max_retries: int = 4,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    sleep: Callable[[float], Awaitable[Any]] | None = None,
    jitter_fn: Callable[[int], float] | None = None,
    **post_kwargs: Any,
) -> httpx.Response:
    """Execute ``client.post`` with rate pacing and retries on transient/429 failures."""
    if max_retries < 0:
        raise ValueError(f"max_retries must be >= 0, got {max_retries}.")

    sleep_fn = (
        sleep
        if sleep is not None
        else (rate_limiter.sleep if rate_limiter is not None else asyncio.sleep)
    )

    for attempt in range(max_retries + 1):
        if rate_limiter is not None:
            await rate_limiter.acquire()

        try:
            response = await client.post(url, **post_kwargs)
        except httpx.TransportError as exc:
            if attempt >= max_retries:
                raise BackendError(
                    f"Transport error calling {url} after {max_retries + 1} attempts: {exc}"
                ) from exc
            delay = _compute_backoff_delay(attempt, base_delay, max_delay, jitter_fn)
            await sleep_fn(delay)
            continue

        if response.status_code < 400:
            return response

        snippet = _body_snippet(response)
        if response.status_code not in _RETRYABLE_STATUS_CODES:
            raise BackendError(f"HTTP {response.status_code} from {url}: {snippet}")

        if attempt >= max_retries:
            if response.status_code == 429:
                raise RateLimitExhaustedError(
                    f"HTTP 429 rate limit exhausted after {max_retries + 1} attempts "
                    f"from {url}: {snippet}"
                )
            raise BackendError(
                f"HTTP {response.status_code} from {url} after {max_retries + 1} "
                f"attempts: {snippet}"
            )

        retry_after = _parse_retry_after(response.headers.get("Retry-After"))
        delay = (
            retry_after
            if retry_after is not None
            else _compute_backoff_delay(attempt, base_delay, max_delay, jitter_fn)
        )
        await sleep_fn(delay)

    raise AssertionError("Unreachable retry loop exit.")
