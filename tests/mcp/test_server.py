"""Tests for the server that lets an assistant drive the library.

The surface it replaces had no tests at all, which is most of why it was replaced. Nothing here touches the network.
"""

import asyncio
import inspect

import pandas as pd
import pytest

from sportsbet.dataloaders import BaseDataLoader, DataLoader
from sportsbet.evaluation import backtest
from sportsbet.mcp import server
from sportsbet.sources import OddsApi

SELECTION = {'stats': 'football-data', 'odds': 'football-data', 'leagues': ['England']}
TOOLS = [
    'available_params',
    'odds_types',
    'extract_train_data',
    'extract_exploration_data',
    'extract_fixtures_data',
    'backtest',
    'fit',
    'bet',
]


def _call(name, **arguments):
    """Call a tool the way an assistant would, and return what it answered."""
    structured = asyncio.run(server.call_tool(name, arguments)).structured_content
    return structured.get('result', structured) if isinstance(structured, dict) else structured


def test_the_library_is_reachable_through_the_tools():
    """Test an assistant can find every capability the Python API has."""
    tools = asyncio.run(server.list_tools())
    assert [tool.name for tool in tools] == TOOLS


def test_no_tool_places_bets():
    """Test the server offers no execution or browser tool, since placing bets is the caller's job."""
    names = [tool.name for tool in asyncio.run(server.list_tools())]
    assert not [name for name in names if name.startswith(('execution_', 'browser_'))]


SELECTS = {'available_params', 'odds_types', 'extract_train_data', 'extract_exploration_data'}
READS = {'extract_fixtures_data', 'backtest', 'fit', 'bet'}


def test_a_tool_is_told_what_to_do_in_its_arguments():
    """Test a tool takes what it needs in its arguments, as the function it wraps does.

    A tool that selects is told the selection. A tool that reads what an extract wrote is told where that file is, so
    the seasons are downloaded once instead of once per call.
    """
    tools = asyncio.run(server.list_tools())
    for tool in tools:
        properties = tool.input_schema['properties']
        assert 'config_path' not in properties
        if tool.name in SELECTS:
            assert 'stats' in properties
        else:
            assert tool.name in READS
            assert 'dataloader' in properties


def test_a_key_is_never_an_argument():
    """Test what a tool is told is the name of the variable holding a secret, never the secret.

    A secret passed as an argument is a secret written into a transcript. A data tool names the variable itself, so it
    has nowhere to put one.
    """
    forbidden = {'key', 'password', 'secret', 'token', 'app_key', 'username', 'credential'}
    tools = asyncio.run(server.list_tools())
    for tool in tools:
        properties = set(tool.input_schema['properties'])
        assert not properties & forbidden, f'`{tool.name}` can be handed {sorted(properties & forbidden)}'
        if tool.name in SELECTS:
            assert 'odds_key_env' in properties


def test_a_tool_can_reach_a_source_that_fetches(monkeypatch):
    """Test the library can open its own event loop while a tool is being answered.

    A tool is answered inside an event loop, and the library opens one of its own to fetch, and a loop cannot be opened
    inside a loop.
    """
    opened = []

    class _Dataloader:
        def extract_train_data(self, **rest):
            asyncio.run(asyncio.sleep(0))
            opened.append(True)
            return pd.DataFrame([{'a': 1}]), pd.DataFrame([{'b': 1}]), pd.DataFrame([{'c': 1}])

    monkeypatch.setattr('sportsbet.mcp._server.build_dataloader', lambda **selection: _Dataloader())
    _call('extract_train_data', **SELECTION)
    assert opened


def test_an_assistant_can_go_from_nothing_to_value_bets(offline_dataloader, tmp_path):
    """Test the whole journey works without a line of Python written by the user.

    It is also the download-once story: the extract writes the dataloader, and everything after it reads that file, so
    a metered odds feed is bought once rather than once per call.
    """
    assert _call('available_params', **SELECTION)
    assert _call('odds_types', **SELECTION)

    saved = str(tmp_path / 'dataloader.pkl')
    train = _call('extract_train_data', **SELECTION, odds_type='market_average', output=saved)
    assert train['X']
    assert train['Y']
    assert train['O']
    assert train['output'] == saved

    assert 'X' in _call('extract_fixtures_data', dataloader=saved)
    assert _call('backtest', dataloader=saved, model='OddsComparisonBettor()', cv=2)

    model = str(tmp_path / 'model.pkl')
    fitted = _call('fit', dataloader=saved, output=model, model='OddsComparisonBettor()')
    assert fitted['output'] == model
    assert fitted['betting_markets']

    assert isinstance(_call('bet', dataloader=saved, bettor=model), list)


def test_the_seasons_are_downloaded_once(offline_dataloader, tmp_path):
    """Test nothing after the extract goes back to the source.

    An agent that backtests, fits and bets used to buy the same seasons three times. With a metered feed that is money,
    and the agent doing the obvious thing is what spent it.
    """
    saved = str(tmp_path / 'dataloader.pkl')
    _call('extract_train_data', **SELECTION, odds_type='market_average', output=saved)

    built = []
    monkey = pytest.MonkeyPatch()
    monkey.setattr('sportsbet.mcp._server.build_dataloader', lambda **rest: built.append(True))
    try:
        _call('backtest', dataloader=saved, model='OddsComparisonBettor()', cv=2)
        model = str(tmp_path / 'model.pkl')
        _call('fit', dataloader=saved, output=model, model='OddsComparisonBettor()')
        _call('bet', dataloader=saved, bettor=model)
        _call('extract_fixtures_data', dataloader=saved)
    finally:
        monkey.undo()
    assert built == []


def test_the_tools_can_be_told_the_model():
    """Test an assistant can name the model and the cross-validation a backtest runs."""
    tools = {tool.name: set(tool.input_schema['properties']) for tool in asyncio.run(server.list_tools())}
    assert 'model' in tools['backtest']
    assert 'model' in tools['fit']
    assert 'cv' in tools['backtest']


def test_the_model_expression_reaches_the_model(offline_dataloader, tmp_path):
    """Test what a tool is told about the model is what the model is given."""
    saved = str(tmp_path / 'dataloader.pkl')
    _call('extract_train_data', **SELECTION, odds_type='market_average', output=saved)
    one = _call('backtest', dataloader=saved, model='OddsComparisonBettor(betting_markets=["home_win"])', cv=2)
    every = _call('backtest', dataloader=saved, model='OddsComparisonBettor()', cv=2)
    assert one[0]['Number of bets'] < every[0]['Number of bets']


def test_backtest_staking_strategy_reaches_model(offline_dataloader, tmp_path):
    """Backtest a bettor whose model expression names a staking strategy and return the staked columns."""
    saved = str(tmp_path / 'dataloader.pkl')
    _call('extract_train_data', **SELECTION, odds_type='market_average', output=saved)
    results = _call('backtest', dataloader=saved, model='OddsComparisonBettor(stake=KellyStaking())', cv=2)
    assert {'Total staked', 'Yield percentage', 'Max drawdown percentage', 'Sharpe ratio'} <= set(results[0])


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
