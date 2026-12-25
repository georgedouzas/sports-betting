"""Fixtures of the source tests."""

import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest


def _serve_status(status: int) -> Iterator[str]:
    """Serve every request with the given status on a local port and yield the server's address."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(status)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            """Keep the test output quiet."""
            return

    server = HTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}'
    finally:
        server.shutdown()


@pytest.fixture
def missing_server() -> Iterator[str]:
    """A local server that answers 404 to everything."""
    yield from _serve_status(404)


@pytest.fixture
def refusing_server() -> Iterator[str]:
    """A local server that answers 401 to everything."""
    yield from _serve_status(401)


Serve = Callable[[str, Callable[[str], bytes]], None]


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Serve:
    """Answer the downloads of a source's module from recorded bytes, chosen by URL, so nothing reaches the network."""

    def install(module: str, answer: Callable[[str], bytes]) -> None:
        monkeypatch.setattr(f'{module}.download', lambda urls: [answer(url) for url in urls])

    return install
