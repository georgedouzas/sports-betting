"""Tests for the items a source holds and the download of their data."""

import traceback

import aiohttp
import pytest

from sportsbet.sources import Item, download

KEY = 'secret'
UNAUTHORIZED = 401


def test_item_keeps_url_and_params():
    """Test an item is where its data lives and which season it is of."""
    item = Item(url='https://example.com/2025.csv', params={'league': 'England', 'division': 1, 'year': 2025})
    assert item == Item(url='https://example.com/2025.csv', params={'league': 'England', 'division': 1, 'year': 2025})
    assert item.params['year'] == 2025  # noqa: PLR2004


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


def test_download_error_status_raises(missing_server):
    """Test a server's error status raises rather than returning its body as data."""
    with pytest.raises(aiohttp.ClientResponseError):
        download([f'{missing_server}/missing.csv'])


def test_download_key_kept_out_of_error(refusing_server):
    """Test a refused request names the URL without its query, so a key in the query never shows, even in a trace."""
    url = f'{refusing_server}/odds'
    with pytest.raises(aiohttp.ClientResponseError) as caught:
        download([f'{url}?date=2026-11-11&apiKey={KEY}'])
    assert caught.value.status == UNAUTHORIZED
    assert url in str(caught.value)
    assert KEY not in ''.join(traceback.format_exception(caught.value))


def test_raw_records_not_exported():
    """Test the items replace the raw items and payloads, which are gone."""
    with pytest.raises(ImportError):
        from sportsbet.sources import RawItem  # noqa: F401, PLC0415
