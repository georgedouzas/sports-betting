"""Tests for the items a source holds and the download of their data."""

import traceback
from http import HTTPStatus

import aiohttp
import pytest

from sportsbet.sources import Item, download

KEY = 'secret'
UNAUTHORIZED = 401
REQUESTS = 4
RETRY_AFTER = 3


def test_item_keeps_url_and_params():
    """Test an item is where its data lives and which season it is of."""
    url = 'https://example.com/2025.csv'
    params = {'league': 'England', 'division': 1, 'year': 2025}
    item = Item(url=url, params=params)
    assert item.url == url
    assert item.params == params


def test_download_keeps_order(tmp_path):
    """Test downloading reads each URL from disk and returns the bytes in the order given."""
    urls = []
    for name in ('a', 'b', 'c'):
        path = tmp_path / name
        path.write_bytes(name.encode())
        urls.append(path.as_uri())
    assert download([urls[2], urls[0], urls[1]]) == [b'c', b'a', b'b']


def test_download_repeated_url_answered_for_each(tmp_path):
    """Test a URL given twice is answered at both places, so items sharing a file each get its bytes."""
    path = tmp_path / 'season'
    path.write_bytes(b'season')
    assert download([path.as_uri(), path.as_uri()]) == [b'season', b'season']


def test_download_error_status_raises_after_one_request(missing_server, waits):
    """Test a server's error status raises at once, rather than returning its body as data or asking again."""
    with pytest.raises(aiohttp.ClientResponseError):
        download([f'{missing_server.url}/missing.csv'])
    assert missing_server.requests == ['/missing.csv']
    assert waits == []


def test_download_gateway_time_out_retried(flaky_server, waits):
    """Test a gateway time-out is asked for again after a second, and its content returned."""
    assert download([f'{flaky_server.url}/season.csv']) == [b'season']
    assert waits == [1]


def test_download_lasting_failure_raises_after_retries(unavailable_server, waits):
    """Test a failure that lasts raises after the first request and three retries, waiting 1, 2 and 4 seconds."""
    with pytest.raises(aiohttp.ClientResponseError) as caught:
        download([f'{unavailable_server.url}/season.csv'])
    assert caught.value.status == HTTPStatus.SERVICE_UNAVAILABLE
    assert len(unavailable_server.requests) == REQUESTS
    assert waits == [1, 2, 4]


def test_download_retry_after_kept(throttling_server, waits):
    """Test a throttled request waits the seconds the server names before asking again."""
    assert download([f'{throttling_server.url}/odds']) == [b'season']
    assert waits == [RETRY_AFTER]


def test_download_key_kept_out_of_error(refusing_server):
    """Test a refused request names the URL without its query, so a key in the query never shows, even in a trace."""
    url = f'{refusing_server.url}/odds'
    with pytest.raises(aiohttp.ClientResponseError) as caught:
        download([f'{url}?date=2026-11-11&apiKey={KEY}'])
    assert caught.value.status == UNAUTHORIZED
    assert url in str(caught.value)
    assert KEY not in ''.join(traceback.format_exception(caught.value))
