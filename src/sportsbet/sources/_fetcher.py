"""Download the items a source holds, over the network or from disk."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse, urlunparse
from urllib.request import url2pathname

import aiohttp
from multidict import CIMultiDict, CIMultiDictProxy
from yarl import URL

ENCODING = 'ISO-8859-1'
FILE_SCHEME = 'file://'
RETRIED_STATUSES = frozenset({429, 502, 503, 504})
RETRY_WAITS = (1, 2, 4)
MAX_RETRY_AFTER = 60.0
MAX_CONNECTIONS = 20


async def _sleep(seconds: float) -> None:
    """Wait the given seconds before a request is sent again."""
    await asyncio.sleep(seconds)


def _read_clock() -> float:
    """Return the time of the running event loop, which the pacing schedules the requests on."""
    return asyncio.get_running_loop().time()


async def _wait_turn(seconds: float) -> None:
    """Wait the given seconds for the turn of a request."""
    await asyncio.sleep(seconds)


def _hide_query(error: aiohttp.ClientResponseError, url: str) -> aiohttp.ClientResponseError:
    """Return the error of a response, naming its URL without the query, so a credential in it never shows."""
    shown = URL(urlunparse(urlparse(url)._replace(query='')))
    request_info = aiohttp.RequestInfo(
        url=shown,
        method=error.request_info.method,
        headers=CIMultiDictProxy(CIMultiDict()),
        real_url=shown,
    )
    return aiohttp.ClientResponseError(request_info, (), status=error.status, message=error.message)


def _retry_wait(error: aiohttp.ClientResponseError, wait: float) -> float:
    """Return the seconds to wait before asking again, the server's `Retry-After` if it names one."""
    named = error.headers.get('Retry-After', '') if error.headers is not None else ''
    return int(named) if named.isdigit() else wait


def _refuse_long_wait(error: aiohttp.ClientResponseError, url: str, seconds: float) -> aiohttp.ClientResponseError:
    """Return the error of a response whose server asks for a longer wait than allowed, naming the wait."""
    hidden = _hide_query(error, url)
    message = f'{error.message}, and the server asks to wait {seconds:g} seconds, more than `max_retry_after` allows'
    return aiohttp.ClientResponseError(hidden.request_info, (), status=error.status, message=message)


def _check_request_interval(request_interval: float | None) -> None:
    """Check the interval is `None` or a positive number, raising `ValueError` naming it otherwise."""
    if request_interval is None or request_interval > 0:
        return
    msg = (
        '`request_interval` is the fewest seconds between the start of two requests, a positive number or `None`. '
        f'Got {request_interval} instead.'
    )
    raise ValueError(msg)


async def _download_remote_content(
    read_once: Callable[[str], Awaitable[str]],
    url: str,
    max_retry_after: float,
) -> str:
    """Return the text of a URL, asking again after a failure that passes.

    A failure that passes is a status of `RETRIED_STATUSES`, a dropped connection, a body cut short or a timeout. Any
    other error status raises at once, naming the URL without its query, and so does a server's wait beyond
    `max_retry_after`.
    """
    for wait in RETRY_WAITS:
        try:
            return await read_once(url)
        except aiohttp.ClientResponseError as error:
            if error.status not in RETRIED_STATUSES:
                raise _hide_query(error, url) from None
            seconds = _retry_wait(error, wait)
            if seconds > max_retry_after:
                raise _refuse_long_wait(error, url, seconds) from None
            await _sleep(seconds)
        except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, TimeoutError):
            await _sleep(wait)
    try:
        return await read_once(url)
    except aiohttp.ClientResponseError as error:
        raise _hide_query(error, url) from None


def _check_max_connections(max_connections: int) -> None:
    """Check the limit is a positive whole number, raising `ValueError` naming it otherwise."""
    if isinstance(max_connections, int) and not isinstance(max_connections, bool) and max_connections > 0:
        return
    msg = f'`max_connections` is the most connections open at once, a positive whole number. Got {max_connections}.'
    raise ValueError(msg)


async def _download_remote_contents(
    urls: list[str],
    headers: Mapping[str, str] | None,
    request_interval: float | None,
    max_connections: int,
    max_retry_after: float,
) -> list[str]:
    """Return the text of several URLs read over the network, sending the headers and keeping the interval.

    Each request, a retry included, takes the next turn under a lock, the interval after the turn before it, and waits
    for it through `_wait_turn` rather than through `_sleep`.
    """
    lock = asyncio.Lock()
    next_start = 0.0
    async with aiohttp.ClientSession(
        raise_for_status=True,
        connector=aiohttp.TCPConnector(limit=max_connections),
        headers=headers,
    ) as client:

        async def read_once(url: str) -> str:
            nonlocal next_start
            if request_interval is not None:
                async with lock:
                    now = _read_clock()
                    start = max(now, next_start)
                    next_start = start + request_interval
                await _wait_turn(start - now)
            async with client.get(url) as response:
                return await response.text(encoding=ENCODING)

        return await asyncio.gather(*[_download_remote_content(read_once, url, max_retry_after) for url in urls])


def _download_local_content(url: str) -> bytes:
    """Return the bytes of a `file://` URL, read from disk."""
    return Path(url2pathname(urlparse(url).path)).read_bytes()


def download(
    urls: list[str],
    *,
    headers: Mapping[str, str] | None = None,
    request_interval: float | None = None,
    max_connections: int = MAX_CONNECTIONS,
    max_retry_after: float = MAX_RETRY_AFTER,
) -> list[bytes]:
    r"""Download the content behind each URL, in the order given.

    A `file://` URL is read from disk and the rest over the network, at most `max_connections` at once, and spaced by
    `request_interval` when it is given. A URL given twice is downloaded once. A request that fails in a way that
    passes, a status of 429, 502, 503 or 504, a dropped connection, a body cut short or a timeout, is sent again up to
    three times, after 1, 2 and 4 seconds or the seconds the server's `Retry-After` names. A wait beyond
    `max_retry_after` and any other error status raise at once, naming the URL without its query string, so a credential
    in the query never shows. No header given appears in an error either.

    Args:
        urls:
            The URLs to download.

        headers:
            The headers sent with every request read over the network, such as `{'X-Api-Key': key}` for a vendor
            that takes its key in a header. A `file://` URL ignores them.

        request_interval:
            The fewest seconds between the start of two requests read over the network, a retry included, such as
            `3` for a vendor that allows 20 requests a minute. The default `None` sends the requests at once. A
            `file://` URL ignores it.

        max_connections:
            The most connections open at once over the network, such as `8` for a vendor that caps the requests it
            serves side by side.

        max_retry_after:
            The most seconds to wait for a server's `Retry-After`, such as `3600` for a vendor whose limit resets on the
            hour. A server that asks for longer raises at once.

    Returns:
        contents:
            The bytes behind each URL, in the order of `urls`.

    Raises:
        ValueError: If `request_interval` is not a positive number, or `max_connections` not a positive whole number.
        aiohttp.ClientResponseError: If a server answers with an error status that is not retried, that outlasts the
            retries, or that asks for a longer wait than `max_retry_after`.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from sportsbet.sources import download
        >>> path = Path(tempfile.mkdtemp()) / 'season.csv'
        >>> _ = path.write_bytes(b'home_team,away_team\nA,B\n')
        >>> download([path.as_uri()])
        [b'home_team,away_team\nA,B\n']
    """
    _check_request_interval(request_interval)
    _check_max_connections(max_connections)
    unique = list(dict.fromkeys(urls))
    remote = [url for url in unique if not url.startswith(FILE_SCHEME)]
    options = (headers, request_interval, max_connections, max_retry_after)
    texts = asyncio.run(_download_remote_contents(remote, *options)) if remote else []
    downloaded = dict(zip(remote, texts, strict=True))
    contents = {
        url: _download_local_content(url) if url.startswith(FILE_SCHEME) else downloaded[url].encode(ENCODING)
        for url in unique
    }
    return [contents[url] for url in urls]


@dataclass(frozen=True)
class Item:
    """A piece of data a source holds, and where to get it.

    Args:
        url:
            Where the data lives, a URL or a `file://` path. It never holds a credential.
        params:
            What the data is of: the season it belongs to, its `league`, `division` and `year`, and anything else the
            source needs to tell its items apart, such as the moment an odds snapshot prices.

    Examples:
        >>> from sportsbet.sources import Item
        >>> item = Item(url='https://example.com/2025.csv', params={'league': 'Ruritania', 'division': 1, 'year': 2025})
        >>> item.params['year']
        2025
    """

    url: str
    params: dict
