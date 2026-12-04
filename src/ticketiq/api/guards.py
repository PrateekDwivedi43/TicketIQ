"""Protections that need no user accounts: size and rate limits, and response headers."""

import threading
import time
from collections import deque

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

MAX_BODY_BYTES = 256 * 1024
# The web app loads nothing from other sites. /docs is not covered: Swagger UI uses a CDN.
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'"
)


class RateLimiter:
    """At most `limit` calls in any `window` seconds, across all callers.

    Global rather than per address: behind a hosting proxy every request can look like it comes
    from one address, and forwarded-address headers can be forged.
    """

    def __init__(self, limit: int, window: float = 60.0, clock=time.monotonic) -> None:
        self.limit, self.window, self.clock = limit, window, clock
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            now = self.clock()
            while self._calls and now - self._calls[0] >= self.window:
                self._calls.popleft()
            if len(self._calls) >= self.limit:
                return False
            self._calls.append(now)
            return True


# Responses that can hold a user's own text must not be kept by browsers or proxies.
PRIVATE_PATHS = ("/tickets", "/stats", "/monitoring", "/me")


def add_guards(app: FastAPI, connect_to: str | None = None) -> None:
    """`connect_to` is the one other origin the web app may call (the sign-in service)."""
    policy = CONTENT_SECURITY_POLICY
    if connect_to:
        policy += f"; connect-src 'self' {connect_to}"

    @app.middleware("http")
    async def guard(request: Request, call_next):
        length = request.headers.get("content-length", "0")
        if length.isdigit() and int(length) > MAX_BODY_BYTES:
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        path = request.url.path
        if path.startswith(PRIVATE_PATHS):
            response.headers["Cache-Control"] = "no-store"
        if path == "/" or path.startswith("/static/"):
            response.headers["Content-Security-Policy"] = policy
            # Revalidate, so a redeployed app is not mixed with cached old files.
            response.headers["Cache-Control"] = "no-cache"
        return response
