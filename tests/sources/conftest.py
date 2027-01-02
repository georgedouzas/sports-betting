"""Fixtures of the source tests."""

import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer

import pytest


@dataclass
class LocalServer:
    """A local server's address, the path and headers of each request it received, and the most it served at once."""

    url: str
    requests: list[str] = field(default_factory=list)
    headers: list[dict[str, str]] = field(default_factory=list)
    serving: int = 0
    peak: int = 0


def _serve_statuses(
    statuses: list[int],
    headers: dict[str, str] | None = None,
    truncated: int = 0,
    hold: float = 0,
) -> Iterator[LocalServer]:
    """Serve requests with the given statuses in turn, the last one repeated, and yield the server.

    A success answers the body `season`, announced longer than it is for the first `truncated` requests. With `hold`,
    the server answers requests side by side, each after holding it that many seconds.
    """
    local = LocalServer(url='')
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            with lock:
                local.headers.append(dict(self.headers.items()))
                local.requests.append(self.path)
                local.serving += 1
                local.peak = max(local.peak, local.serving)
            time.sleep(hold)
            with lock:
                local.serving -= 1
            status = statuses[min(len(local.requests), len(statuses)) - 1]
            body = b'season' if status == HTTPStatus.OK else b''
            self.send_response(status)
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            cut = len(local.requests) <= truncated
            self.send_header('Content-Length', str(len(body) + cut))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            """Keep the test output quiet."""
            return

    server = (ThreadingHTTPServer if hold else HTTPServer)(('127.0.0.1', 0), Handler)
    local.url = f'http://127.0.0.1:{server.server_port}'
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield local
    finally:
        server.shutdown()


@pytest.fixture
def content_server() -> Iterator[LocalServer]:
    """A local server that answers the content to everything."""
    yield from _serve_statuses([HTTPStatus.OK])


@pytest.fixture
def missing_server() -> Iterator[LocalServer]:
    """A local server that answers 404 to everything."""
    yield from _serve_statuses([HTTPStatus.NOT_FOUND])


@pytest.fixture
def refusing_server() -> Iterator[LocalServer]:
    """A local server that answers 401 to everything."""
    yield from _serve_statuses([HTTPStatus.UNAUTHORIZED])


@pytest.fixture
def flaky_server() -> Iterator[LocalServer]:
    """A local server that answers 504 once and then the content."""
    yield from _serve_statuses([HTTPStatus.GATEWAY_TIMEOUT, HTTPStatus.OK])


@pytest.fixture
def unavailable_server() -> Iterator[LocalServer]:
    """A local server that answers 503 to everything."""
    yield from _serve_statuses([HTTPStatus.SERVICE_UNAVAILABLE])


@pytest.fixture
def throttling_server() -> Iterator[LocalServer]:
    """A local server that answers 429 with a wait of 3 seconds once, and then the content."""
    yield from _serve_statuses([HTTPStatus.TOO_MANY_REQUESTS, HTTPStatus.OK], headers={'Retry-After': '3'})


@pytest.fixture
def resetting_server() -> Iterator[LocalServer]:
    """A local server that answers 429 with a wait of two minutes once, as a later reset does, then the content."""
    yield from _serve_statuses([HTTPStatus.TOO_MANY_REQUESTS, HTTPStatus.OK], headers={'Retry-After': '120'})


@pytest.fixture
def truncating_server() -> Iterator[LocalServer]:
    """A local server that announces a longer body than it sends once, and then sends the whole content."""
    yield from _serve_statuses([HTTPStatus.OK], truncated=1)


@pytest.fixture
def cutting_server() -> Iterator[LocalServer]:
    """A local server that announces a longer body than it sends to everything."""
    yield from _serve_statuses([HTTPStatus.OK], truncated=sys.maxsize)


@pytest.fixture
def busy_server() -> Iterator[LocalServer]:
    """A local server that answers requests side by side, each after a tenth of a second, and counts them at once."""
    yield from _serve_statuses([HTTPStatus.OK], hold=0.1)


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the waits between retries instead of sleeping them."""
    recorded: list[float] = []

    async def record(seconds: float) -> None:
        recorded.append(seconds)

    monkeypatch.setattr('sportsbet.sources._fetcher._sleep', record)
    return recorded


Serve = Callable[[str, Callable[[str], bytes]], None]


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Serve:
    """Answer the downloads of a source's module from recorded bytes, chosen by URL, so nothing reaches the network."""

    def install(module: str, answer: Callable[[str], bytes]) -> None:
        monkeypatch.setattr(f'{module}.download', lambda urls, **_options: [answer(url) for url in urls])

    return install


@pytest.fixture
def paced(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Give the pacing a clock frozen at zero, and record the start it gives each request instead of waiting for it."""
    starts: list[float] = []

    async def record(seconds: float) -> None:
        starts.append(seconds)

    monkeypatch.setattr('sportsbet.sources._fetcher._read_clock', lambda: 0.0)
    monkeypatch.setattr('sportsbet.sources._fetcher._wait_turn', record)
    return starts
