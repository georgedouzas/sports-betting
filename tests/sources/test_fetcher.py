"""Tests for the items a source holds and the download of their data."""

import time
import traceback
from http import HTTPStatus
from itertools import pairwise

import aiohttp
import pytest

from sportsbet.sources import Item, download

KEY = 'secret'
UNAUTHORIZED = 401
REQUESTS = 4
RETRY_AFTER = 3
KEY_HEADER = {'X-Api-Key': KEY}
BEARER_HEADER = {'Authorization': f'Bearer {KEY}'}
INTERVAL = 0.2
FILE_INTERVAL = 60
FILE_READ_SECONDS = 1


def _read_received(server, names):
    """Return the headers of each request the server received, kept to the given names."""
    return [{name: headers.get(name) for name in names} for headers in server.headers]


def _check_spaced(starts, count):
    """Check the requests were given one start each, every start at least the interval after the one before it."""
    ordered = sorted(starts)
    assert len(ordered) == count
    assert all(later >= earlier + INTERVAL for earlier, later in pairwise(ordered))


def _format_error(error):
    """Return the formatted traceback of an error, its chained errors included."""
    return ''.join(traceback.format_exception(error))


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


def test_download_long_retry_after_kept_when_allowed(resetting_server, waits):
    """Test a wait longer than a minute is kept when the caller allows it, rather than asking again too soon."""
    assert download([f'{resetting_server.url}/odds'], max_retry_after=3600) == [b'season']
    assert waits == [120]


def test_download_retry_after_beyond_allowed_raises(resetting_server, waits):
    """Test a wait longer than the caller allows raises at once, naming the wait, rather than failing after retries."""
    with pytest.raises(aiohttp.ClientResponseError, match='120 seconds') as caught:
        download([f'{resetting_server.url}/odds?apiKey={KEY}'], headers=KEY_HEADER)
    assert caught.value.status == HTTPStatus.TOO_MANY_REQUESTS
    assert len(resetting_server.requests) == 1
    assert waits == []
    assert KEY not in _format_error(caught.value)


def test_download_key_kept_out_of_error(refusing_server):
    """Test a refused request names the URL without its query, so a key in the query never shows, even in a trace."""
    url = f'{refusing_server.url}/odds'
    with pytest.raises(aiohttp.ClientResponseError) as caught:
        download([f'{url}?date=2026-11-11&apiKey={KEY}'])
    assert caught.value.status == UNAUTHORIZED
    assert url in str(caught.value)
    assert KEY not in _format_error(caught.value)


def test_download_truncated_body_retried(truncating_server, waits):
    """Test a body cut short is asked for again after a second, and its whole content returned."""
    assert download([f'{truncating_server.url}/season.csv']) == [b'season']
    assert waits == [1]


def test_download_body_cut_every_time_raises(cutting_server, waits):
    """Test a body cut short on every request raises after three retries, never showing the key sent in a header."""
    with pytest.raises(aiohttp.ClientPayloadError) as caught:
        download([f'{cutting_server.url}/odds'], headers=KEY_HEADER)
    assert len(cutting_server.requests) == REQUESTS
    assert waits == [1, 2, 4]
    assert KEY not in _format_error(caught.value)


def test_download_headers_sent_with_every_request(content_server):
    """Test a key given in a header reaches the server with each URL."""
    urls = [f'{content_server.url}/a', f'{content_server.url}/b']
    assert download(urls, headers=KEY_HEADER) == [b'season', b'season']
    assert _read_received(content_server, KEY_HEADER) == [KEY_HEADER, KEY_HEADER]


def test_download_headers_kept_by_retry(flaky_server, waits):
    """Test a retried request sends the headers the first one sent."""
    assert download([f'{flaky_server.url}/odds'], headers=BEARER_HEADER) == [b'season']
    assert _read_received(flaky_server, BEARER_HEADER) == [BEARER_HEADER, BEARER_HEADER]
    assert waits == [1]


def test_download_header_key_kept_out_of_refusal(refusing_server):
    """Test a refused request never shows the key it sent in a header, even in a trace."""
    with pytest.raises(aiohttp.ClientResponseError) as caught:
        download([f'{refusing_server.url}/odds'], headers=KEY_HEADER)
    assert caught.value.status == UNAUTHORIZED
    assert KEY not in _format_error(caught.value)


def test_download_header_key_kept_out_of_lasting_failure(unavailable_server, waits):
    """Test a failure that outlasts the retries never shows the key it sent in a header."""
    with pytest.raises(aiohttp.ClientResponseError) as caught:
        download([f'{unavailable_server.url}/odds'], headers=KEY_HEADER)
    assert caught.value.status == HTTPStatus.SERVICE_UNAVAILABLE
    assert len(unavailable_server.requests) == REQUESTS
    assert KEY not in _format_error(caught.value)


def test_download_request_interval_spaces_requests(content_server, paced):
    """Test each request starts at least the interval after the one before it."""
    urls = [f'{content_server.url}/{name}' for name in ('a', 'b', 'c')]
    assert download(urls, request_interval=INTERVAL) == [b'season'] * len(urls)
    assert len(content_server.requests) == len(urls)
    _check_spaced(paced, len(urls))


def test_download_request_interval_holds_retries(flaky_server, waits, paced):
    """Test a retry waits for its own turn, so the retried and the other requests keep the interval."""
    urls = [f'{flaky_server.url}/a', f'{flaky_server.url}/b']
    assert download(urls, request_interval=INTERVAL) == [b'season', b'season']
    assert len(flaky_server.requests) == len(urls) + 1
    _check_spaced(paced, len(urls) + 1)
    assert waits == [1]


def test_download_connections_limited(busy_server):
    """Test a call opens no more connections at once than `max_connections`, so a vendor's cap is kept."""
    urls = [f'{busy_server.url}/{name}' for name in ('a', 'b', 'c')]
    assert download(urls, max_connections=1) == [b'season'] * len(urls)
    assert busy_server.peak == 1


@pytest.mark.parametrize('max_connections', [0, -1, 1.5])
def test_download_max_connections_not_positive_refused(content_server, max_connections):
    """Test a connection limit that is not a positive whole number raises naming it before any request is sent."""
    with pytest.raises(ValueError, match='`max_connections`'):
        download([f'{content_server.url}/a'], max_connections=max_connections)
    assert content_server.requests == []


@pytest.mark.parametrize('request_interval', [0, -1])
def test_download_request_interval_not_positive_refused(content_server, request_interval):
    """Test an interval that is not positive raises naming it before any request is sent."""
    with pytest.raises(ValueError, match='`request_interval`'):
        download([f'{content_server.url}/a'], request_interval=request_interval)
    assert content_server.requests == []


def test_download_request_interval_ignored_by_files(tmp_path):
    """Test files on disk are read without waiting for the interval."""
    urls = []
    for name in ('a', 'b', 'c'):
        path = tmp_path / name
        path.write_bytes(name.encode())
        urls.append(path.as_uri())
    start = time.monotonic()
    assert download(urls, request_interval=FILE_INTERVAL) == [b'a', b'b', b'c']
    assert time.monotonic() - start < FILE_READ_SECONDS
