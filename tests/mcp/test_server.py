"""Tests for the server that lets an assistant drive the library.

The surface it replaces had no tests at all, which is most of why it was replaced. Nothing here touches the network.
"""

import asyncio
import importlib
import inspect
import sys

import pandas as pd
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from sportsbet.dataloaders import DataLoader
from sportsbet.evaluation import backtest
from sportsbet.mcp import server
from sportsbet.sources import (
    FootballOddsApiOddsSource,
    OddsApiOddsSource,
    OddsRelayOddsSource,
    SampleSoccerStatsSource,
)

SELECTION = {'stats': 'football_data', 'odds': 'football_data', 'leagues': ['England']}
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


SELECTS = {'available_params', 'odds_types', 'extract_train_data', 'extract_exploration_data'}

READS = {'extract_fixtures_data', 'backtest', 'fit', 'bet'}

UNREACHABLE = {'self', 'param_grid', 'key', 'classifier', 'X', 'Y', 'O', 'bettor'}

ODDS_SETTINGS = ('key_env', 'markets', 'bookmakers', 'regions', 'opening', 'request_interval')
ODDS_RENAMED = {name: f'odds_{name}' for name in ODDS_SETTINGS} | {
    'region': 'odds_regions',
}


def _tools():
    """Return every tool and what it can be told."""
    return {tool.name: set(tool.input_schema['properties']) for tool in asyncio.run(server.list_tools())}


def _parameters(callable_):
    """Return the parameters of an API callable that a tool should be able to reach."""
    return {name for name in inspect.signature(callable_).parameters if name not in UNREACHABLE}


def test_server_without_mcp_extra_names_it(monkeypatch):
    """Test importing the server without the `mcp` package says which extra to install."""
    for name in [name for name in sys.modules if name == 'mcp' or name.startswith(('mcp.', 'sportsbet.mcp'))]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, 'mcp', None)
    with pytest.raises(ImportError, match=r"pip install 'sports-betting\[mcp\]'"):
        importlib.import_module('sportsbet.mcp')


async def _call_over_stdio(name, arguments):
    """Call a tool of a server started the way a client starts it, and return the result the client receives."""
    command = StdioServerParameters(command=sys.executable, args=['-c', 'from sportsbet.mcp import run; run()'])
    async with stdio_client(command) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        return await session.call_tool(name, arguments)


def test_server_client_receives_reason_of_failure():
    """Test a client is told why a tool failed, in the message the library raised."""
    result = asyncio.run(_call_over_stdio('available_params', {'stats': 'unknown'}))
    assert result.is_error
    assert [content.text for content in result.content] == [
        'Error executing tool available_params: `unknown` is not a statistics source. '
        'Available: euro_league, football_data, nba.',
    ]


def test_server_unknown_model_named_in_error(offline_dataloader, tmp_path):
    """Test a model that does not exist fails with a message naming it and showing how to write one."""
    saved = str(tmp_path / 'dataloader.pkl')
    _call('extract_train_data', **SELECTION, output=saved)
    with pytest.raises(Exception, match=r'Error executing tool backtest: .*`wishful`.*OddsComparisonBettor'):
        _call('backtest', dataloader=saved, model='wishful')


def test_server_lists_every_tool():
    """Test an assistant can find every capability the Python API has."""
    tools = asyncio.run(server.list_tools())
    assert [tool.name for tool in tools] == TOOLS


def test_server_tools_take_selection_or_saved_file():
    """Test a tool takes what it needs in its arguments, as the function it wraps does."""
    tools = asyncio.run(server.list_tools())
    for tool in tools:
        properties = tool.input_schema['properties']
        assert 'config_path' not in properties
        if tool.name in SELECTS:
            assert 'stats' in properties
        else:
            assert tool.name in READS
            assert 'dataloader' in properties


def test_server_tools_take_no_secret():
    """Test what a tool is told is the name of the variable holding a secret, never the secret."""
    forbidden = {'key', 'password', 'secret', 'token', 'app_key', 'username', 'credential'}
    tools = asyncio.run(server.list_tools())
    for tool in tools:
        properties = set(tool.input_schema['properties'])
        assert not properties & forbidden, f'`{tool.name}` can be handed {sorted(properties & forbidden)}'
        if tool.name in SELECTS:
            assert 'odds_key_env' in properties


def test_extract_train_data_opens_own_event_loop(monkeypatch):
    """Test the library can open its own event loop while a tool is being answered."""
    opened = []

    class _Dataloader:
        def extract_train_data(self):
            asyncio.run(asyncio.sleep(0))
            opened.append(True)
            return pd.DataFrame([{'a': 1}]), pd.DataFrame([{'b': 1}]), pd.DataFrame([{'c': 1}])

    monkeypatch.setattr('sportsbet.mcp._server.build_dataloader', lambda **selection: _Dataloader())
    _call('extract_train_data', **SELECTION)
    assert opened


def test_available_params_keeps_selection(offline_dataloader):
    """Test only the params of the selected leagues are listed."""
    expected = [params for params in SampleSoccerStatsSource().get_all_params() if params['league'] == 'England']
    assert _call('available_params', **SELECTION) == expected


def test_available_params_without_selection_lists_everything(offline_dataloader):
    """Test every param is listed when nothing is selected."""
    assert _call('available_params', stats='football_data') == SampleSoccerStatsSource().get_all_params()


def test_server_journey_to_value_bets(offline_dataloader, tmp_path):
    """Test the whole journey works without a line of Python written by the user."""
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


def test_server_readers_never_rebuild_dataloader(offline_dataloader, tmp_path):
    """Test nothing after the extract goes back to the source."""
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


def test_backtest_takes_model_and_cv():
    """Test an assistant can name the model and the cross-validation a backtest runs."""
    tools = {tool.name: set(tool.input_schema['properties']) for tool in asyncio.run(server.list_tools())}
    assert 'model' in tools['backtest']
    assert 'model' in tools['fit']
    assert 'cv' in tools['backtest']


def test_backtest_passes_model_expression(offline_dataloader, tmp_path):
    """Test what a tool is told about the model is what the model is given."""
    saved = str(tmp_path / 'dataloader.pkl')
    _call('extract_train_data', **SELECTION, odds_type='market_average', output=saved)
    one = _call(
        'backtest',
        dataloader=saved,
        model='OddsComparisonBettor(betting_markets=["moneyline_home_regulation"])',
        cv=2,
    )
    every = _call('backtest', dataloader=saved, model='OddsComparisonBettor()', cv=2)
    assert one[0]['Number of bets'] < every[0]['Number of bets']


def test_backtest_staking_strategy_reaches_model(offline_dataloader, tmp_path):
    """Backtest a bettor whose model expression names a staking strategy and return the staked columns."""
    saved = str(tmp_path / 'dataloader.pkl')
    _call('extract_train_data', **SELECTION, odds_type='market_average', output=saved)
    results = _call('backtest', dataloader=saved, model='OddsComparisonBettor(stake=KellyStaking())', cv=2)
    assert {'Total staked', 'Yield percentage', 'Max drawdown percentage', 'Sharpe ratio'} <= set(results[0])


def test_backtest_resampling_returns_bounds(offline_dataloader, tmp_path):
    """Return the bounds of the yields the Python API reports, at the confidence level given."""
    saved = str(tmp_path / 'dataloader.pkl')
    _call('extract_train_data', **SELECTION, odds_type='market_average', output=saved)
    call = {'dataloader': saved, 'model': 'OddsComparisonBettor()', 'cv': 2, 'n_resamples': 200, 'random_state': 0}
    wide = _call('backtest', **call)
    narrow = _call('backtest', **call, confidence_level=0.5)
    assert wide == _call('backtest', **call)
    lower, upper = 'Yield percentage lower bound', 'Yield percentage upper bound'
    for wide_record, narrow_record in zip(wide, narrow, strict=True):
        assert wide_record[lower] < narrow_record[lower] < narrow_record[upper] < wide_record[upper]


@pytest.mark.parametrize(
    ('tool', 'api', 'renamed', 'skipped'),
    [
        ('extract_train_data', DataLoader.__init__, {}, set()),
        ('extract_train_data', OddsApiOddsSource.__init__, ODDS_RENAMED, set()),
        ('extract_train_data', OddsRelayOddsSource.__init__, ODDS_RENAMED, set()),
        ('extract_train_data', FootballOddsApiOddsSource.__init__, ODDS_RENAMED, set()),
        ('extract_exploration_data', DataLoader.__init__, {}, {'odds_type'}),
        ('backtest', backtest, {}, set()),
    ],
)
def test_server_tools_reach_api_parameters(tool, api, renamed, skipped):
    """Test every parameter of the Python API can be given to the tool that wraps it."""
    properties = _tools()[tool]
    wanted = {renamed.get(name, name) for name in _parameters(api) - skipped}
    assert not wanted - properties, f'`{tool}` cannot reach {sorted(wanted - properties)}'


def test_extract_train_data_configures_sources():
    """Test a data source is chosen and configured from a tool, as it is from Python."""
    properties = _tools()['extract_train_data']
    assert {'stats', 'odds', 'odds_key_env', 'odds_markets', 'odds_regions', 'odds_bookmakers', 'aliases'} <= properties
    assert 'odds_moments' not in properties


def test_server_tools_take_event_moments():
    """Test the event arguments are reachable, since they are what decide the moment a model bets at."""
    tools = _tools()
    moment = {'target_event_status', 'target_event_time', 'input_event_status', 'input_event_time'}
    assert moment <= tools['extract_train_data']
    assert moment <= tools['extract_exploration_data']
    assert 'drop_na_thres' not in tools['extract_train_data'] | tools['extract_exploration_data']


def test_server_readers_take_saved_dataloader():
    """Test the seasons are bought once."""
    tools = _tools()
    assert 'output' in tools['extract_train_data']
    for reader in ('extract_fixtures_data', 'backtest', 'fit', 'bet'):
        assert 'dataloader' in tools[reader], f'`{reader}` does not read the saved dataloader'
    assert 'stats' not in tools['backtest']
    assert 'stats' not in tools['bet']


def test_fit_writes_bettor_bet_reads():
    """Test a model is fitted once and read back, rather than fitted again for every bet."""
    tools = _tools()
    assert 'output' in tools['fit']
    assert 'bettor' in tools['bet']
    assert 'model' not in tools['bet']


def test_extract_exploration_data_takes_no_odds_type():
    """Leave out the odds type, which the features alone do not use."""
    assert 'odds_type' not in _tools()['extract_exploration_data']
