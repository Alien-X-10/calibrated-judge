from __future__ import annotations

import httpx
import pytest

from calibrated_judge.backends import (
    BackendError,
    DailyQuotaExceededError,
    RateLimiter,
    RateLimitExhaustedError,
    request_with_retries,
)


class _FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, duration: float) -> None:
        self.sleeps.append(duration)
        self.now += duration


class TestRateLimiter:
    async def test_rpm_pacing_sleeps_exact_window_duration(self) -> None:
        clock = _FakeClock(initial=100.0)
        limiter = RateLimiter(rpm=2, clock=clock, sleep=clock.sleep)

        await limiter.acquire()
        await limiter.acquire()
        assert clock.sleeps == []

        # 3rd request hits 2-RPM limit -> must wait 60s
        await limiter.acquire()
        assert clock.sleeps == [60.0]
        assert clock.now == 160.0

        # 4th request fits in the new window without sleeping
        await limiter.acquire()
        assert clock.sleeps == [60.0]

        # Advance 15s and make a 5th request -> oldest in new window is at 160.0,
        # current time is 175.0, so remaining window wait is 45.0s
        clock.now += 15.0
        await limiter.acquire()
        assert clock.sleeps == [60.0, 45.0]
        assert limiter.daily_count == 5

    async def test_rpd_exhaustion_raises_daily_quota_error(self) -> None:
        clock = _FakeClock()
        limiter = RateLimiter(rpm=10, rpd=3, clock=clock, sleep=clock.sleep)

        await limiter.acquire()
        await limiter.acquire()
        await limiter.acquire()
        assert limiter.daily_count == 3

        with pytest.raises(DailyQuotaExceededError, match="3/3"):
            await limiter.acquire()
        assert clock.sleeps == []


class TestRequestWithRetries:
    async def test_retry_after_header_honored_on_429(self) -> None:
        clock = _FakeClock()
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "2.5"},
                    json={"error": "rate limited"},
                )
            return httpx.Response(200, json={"ok": True})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await request_with_retries(
                client,
                "https://example.test/v1/chat",
                sleep=clock.sleep,
                json={"ping": 1},
            )

        assert resp.status_code == 200
        assert attempts == 2
        assert clock.sleeps == [2.5]

    async def test_retries_transient_503_and_transport_error(self) -> None:
        clock = _FakeClock()
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise httpx.ConnectError("connection reset", request=request)
            if attempts == 2:
                return httpx.Response(503, text="service unavailable")
            return httpx.Response(200, json={"ok": True})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await request_with_retries(
                client,
                "https://example.test/v1/chat",
                base_delay=1.0,
                sleep=clock.sleep,
                jitter_fn=lambda _: 0.25,
                json={},
            )

        assert resp.status_code == 200
        assert attempts == 3
        assert clock.sleeps == [1.25, 2.25]

    async def test_exhausted_429_raises_rate_limit_exhausted_error(self) -> None:
        clock = _FakeClock()
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(429, text="too many requests")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(RateLimitExhaustedError, match="429"):
                await request_with_retries(
                    client,
                    "https://example.test/v1/chat",
                    max_retries=2,
                    base_delay=0.5,
                    sleep=clock.sleep,
                    jitter_fn=lambda _: 0.0,
                )

        assert attempts == 3
        assert clock.sleeps == [0.5, 1.0]

    async def test_non_retryable_4xx_fails_immediately(self) -> None:
        clock = _FakeClock()
        attempts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(400, text="bad schema payload")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(BackendError, match=r"HTTP 400.*bad schema payload"):
                await request_with_retries(
                    client,
                    "https://example.test/v1/chat",
                    max_retries=4,
                    sleep=clock.sleep,
                )

        assert attempts == 1
        assert clock.sleeps == []
