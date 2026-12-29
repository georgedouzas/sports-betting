"""Download the items a source holds, over the network or from disk."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import asyncio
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
MAX_RETRY_AFTER = 60


async def _sleep(seconds: float) -> None:
    """Wait the given seconds before a request is sent again."""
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
    return min(int(named), MAX_RETRY_AFTER) if named.isdigit() else wait


async def _read_remote_content(client: aiohttp.ClientSession, url: str) -> str:
    """Return the text of a URL, read over the network in one request."""

    async with client.get(url) as response:
        return await response.text(encoding=ENCODING)


async def _download_remote_content(client: aiohttp.ClientSession, url: str) -> str:
    """Return the text of a URL, asking again after a failure that passes.

    A failure that passes is a status of `RETRIED_STATUSES`, a dropped connection or a timeout. Any other error status
    raises at once, naming the URL without its query.
    """
    for wait in RETRY_WAITS:
        try:
            return await _read_remote_content(client, url)
        except aiohttp.ClientResponseError as error:
            if error.status not in RETRIED_STATUSES:
                raise _hide_query(error, url) from None
            await _sleep(_retry_wait(error, wait))
        except (aiohttp.ClientConnectionError, TimeoutError):
            await _sleep(wait)
    try:
        return await _read_remote_content(client, url)
    except aiohttp.ClientResponseError as error:
        raise _hide_query(error, url) from None


async def _download_remote_contents(urls: list[str]) -> list[str]:
    """Return the text of several URLs, read over the network at once."""
    connections_limit = 20
    async with aiohttp.ClientSession(
        raise_for_status=True,
        connector=aiohttp.TCPConnector(limit=connections_limit),
    ) as client:
        return await asyncio.gather(*[_download_remote_content(client, url) for url in urls])


def _download_local_content(url: str) -> bytes:
    """Return the bytes of a `file://` URL, read from disk."""
    return Path(url2pathname(urlparse(url).path)).read_bytes()


def download(urls: list[str]) -> list[bytes]:
    r"""Download the content behind each URL, in the order given.

    A `file://` URL is read from disk and the rest over the network, all at once. A URL given twice is downloaded
    once. A request that fails in a way that passes, a status of 429, 502, 503 or 504, a dropped connection or a
    timeout, is sent again up to three times, after 1, 2 and 4 seconds or the seconds the server's `Retry-After` names,
    at most 60. Any other error status raises at once, naming the URL without its query string, so a credential in the
    query never shows.

    Args:
        urls:
            The URLs to download.

    Returns:
        contents:
            The bytes behind each URL, in the order of `urls`.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from sportsbet.sources import download
        >>> path = Path(tempfile.mkdtemp()) / 'season.csv'
        >>> _ = path.write_bytes(b'home_team,away_team\nA,B\n')
        >>> download([path.as_uri()])
        [b'home_team,away_team\nA,B\n']
    """
    unique = list(dict.fromkeys(urls))
    remote = [url for url in unique if not url.startswith(FILE_SCHEME)]
    texts = asyncio.run(_download_remote_contents(remote)) if remote else []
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
