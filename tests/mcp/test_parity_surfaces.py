"""Test the tools reach what the Python API reaches.

The surfaces drifted apart once and nothing noticed, because nothing was watching. A surface gained saved artifacts and
the event arguments that decide the moment a model bets at, and the tools kept neither, so an agent could not choose the
moment and re-downloaded the seasons on every call. With a metered odds feed that is money.

This watches. A parameter added to the Python API and not to the tool that wraps it fails here.
"""

import asyncio
import inspect

import pytest

from sportsbet.dataloaders import BaseDataLoader, DataLoader
from sportsbet.evaluation import backtest
from sportsbet.mcp import server
from sportsbet.sources import OddsApi

UNREACHABLE = {'self', 'param_grid', 'key', 'classifier', 'X', 'Y', 'O', 'bettor'}
ODDS_RENAMED = {name: f'odds_{name}' for name in ('key_env', 'markets', 'regions', 'moments')}


def _tools():
    """Return every tool and what it can be told."""
    return {tool.name: set(tool.input_schema['properties']) for tool in asyncio.run(server.list_tools())}


def _parameters(callable_):
    """Return the parameters of an API callable that a tool should be able to reach."""
    return {name for name in inspect.signature(callable_).parameters if name not in UNREACHABLE}


@pytest.mark.parametrize(
    ('tool', 'api', 'renamed'),
    [
        ('extract_train_data', BaseDataLoader.extract_train_data, {}),
        ('extract_train_data', DataLoader.__init__, {}),
        ('extract_train_data', OddsApi.__init__, ODDS_RENAMED),
        ('extract_exploration_data', BaseDataLoader.extract_exploration_data, {}),
        ('backtest', backtest, {}),
    ],
)
def test_a_tool_reaches_what_the_api_reaches(tool, api, renamed):
    """Test every parameter of the Python API can be given to the tool that wraps it."""
    properties = _tools()[tool]
    wanted = {renamed.get(name, name) for name in _parameters(api)}
    assert not wanted - properties, f'`{tool}` cannot reach {sorted(wanted - properties)}'


def test_the_sources_can_be_configured():
    """Test a data source is chosen and configured from a tool, as it is from Python.

    A source is where the data comes from and how it is bought, so a tool set that cannot configure one cannot reach
    most of the library.
    """
    properties = _tools()['extract_train_data']
    assert {'stats', 'odds', 'odds_key_env', 'odds_markets', 'odds_regions', 'odds_moments', 'aliases'} <= properties


def test_an_agent_can_choose_the_moment_it_bets_at():
    """Test the event arguments are reachable, since they are what decide the moment a model bets at.

    A tool set without them can only bet the one way, and the moment is most of what a betting model is about.
    """
    tools = _tools()
    moment = {'target_event_status', 'target_event_time', 'input_event_status', 'input_event_time', 'drop_na_thres'}
    assert moment <= tools['extract_train_data']
    assert moment <= tools['extract_exploration_data']


def test_an_agent_downloads_once_and_reuses_it():
    """Test the seasons are bought once.

    Everything after the extract reads what it wrote. A tool set that rebuilt from the selection each time would buy the
    same seasons again on every call, and a metered feed charges for each of them.
    """
    tools = _tools()
    assert 'output' in tools['extract_train_data']
    for reader in ('extract_fixtures_data', 'backtest', 'fit', 'bet'):
        assert 'dataloader' in tools[reader], f'`{reader}` does not read the saved dataloader'
    assert 'stats' not in tools['backtest']
    assert 'stats' not in tools['bet']


def test_an_agent_fits_once_and_reuses_it():
    """Test a model is fitted once and read back, rather than fitted again for every bet."""
    tools = _tools()
    assert 'output' in tools['fit']
    assert 'bettor' in tools['bet']
    assert 'model' not in tools['bet']


def test_no_tool_takes_a_secret():
    """Test a secret is never a tool argument, since a tool argument is written into a transcript."""
    forbidden = {'key', 'password', 'secret', 'token', 'app_key', 'username', 'credential'}
    for name, properties in _tools().items():
        assert not properties & forbidden, f'`{name}` can be handed {sorted(properties & forbidden)}'
