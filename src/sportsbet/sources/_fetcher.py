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

CONNECTIONS_LIMIT = 20
ENCODING = 'ISO-8859-1'
FILE_SCHEME = 'file://'


def _remove_query(url: str) -> str:
    """Return a URL without its query string, so a credential in the query never reaches an error."""
    return urlunparse(urlparse(url)._replace(query=''))


async def _download_remote_content(client: aiohttp.ClientSession, url: str) -> str:
    """Return the text of a URL, read over the network, naming it without its query if the server answers an error."""
    try:
        async with client.get(url) as response:
            return await response.text(encoding=ENCODING)
    except aiohttp.ClientResponseError as error:
        shown = URL(_remove_query(url))
        request_info = aiohttp.RequestInfo(
            url=shown,
            method=error.request_info.method,
            headers=CIMultiDictProxy(CIMultiDict()),
            real_url=shown,
        )
        raise aiohttp.ClientResponseError(
            request_info,
            (),
            status=error.status,
            message=error.message,
        ) from None


async def _download_remote_contents(urls: list[str]) -> list[str]:
    """Return the text of several URLs, read over the network at once."""

    async with aiohttp.ClientSession(
        raise_for_status=True,
        connector=aiohttp.TCPConnector(limit=CONNECTIONS_LIMIT),
    ) as client:
        return await asyncio.gather(*[_download_remote_content(client, url) for url in urls])


def _download_local_content(url: str) -> bytes:
    """Return the bytes of a `file://` URL, read from disk."""
    return Path(url2pathname(urlparse(url).path)).read_bytes()


def download(urls: list[str]) -> list[bytes]:
    r"""Download the content behind each URL, in the order given.

    A `file://` URL is read from disk and the rest over the network, all at once. A URL given twice is downloaded
    once. An error status raises, naming the URL without its query string, so a credential in the query never shows.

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
