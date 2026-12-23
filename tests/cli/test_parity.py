"""Test the command line reaches what the Python API reaches.

The command line drifted behind the Python API once already, and nothing noticed, because nothing was watching. These
tests watch: a parameter added to the API and not to the command line fails here.
"""

import inspect

import pytest

from sportsbet.cli import main
from sportsbet.dataloaders import BaseDataLoader, DataLoader
from sportsbet.evaluation import backtest
from sportsbet.sources import OddsApi

UNREACHABLE = {'self', 'param_grid', 'key', 'classifier', 'X', 'Y', 'O', 'bettor'}


def _options(command):
    """Return what a command can be told, by the names the library gives those things."""
    found = main
    for name in command:
        found = found.commands[name]
    return {param.name for param in found.params}


def _list_commands(group, path=()):
    """Return the path of every command under a group."""
    commands = []
    for name, command in group.commands.items():
        if hasattr(command, 'commands'):
            commands.extend(_list_commands(command, (*path, name)))
        else:
            commands.append([*path, name])
    return commands


def _parameters(callable_):
    """Return the parameters of an API callable that a command should be able to reach."""
    return {name for name in inspect.signature(callable_).parameters if name not in UNREACHABLE}


@pytest.mark.parametrize(
    ('command', 'api', 'renamed'),
    [
        (['dataloader', 'train', 'extract'], BaseDataLoader.extract_train_data, {}),
        (['dataloader', 'exploration', 'extract'], BaseDataLoader.extract_exploration_data, {}),
        (['evaluation', 'backtest'], backtest, {}),
        (
            ['dataloader', 'train', 'extract'],
            OddsApi.__init__,
            {name: f'odds_{name}' for name in ('key_env', 'markets', 'regions', 'moments')},
        ),
        (['dataloader', 'train', 'extract'], DataLoader.__init__, {}),
    ],
)
def test_a_command_reaches_what_the_api_reaches(command, api, renamed):
    """Test every parameter of the Python API can be given to the command line."""
    options = _options(command)
    wanted = {renamed.get(name, name) for name in _parameters(api)}
    assert not wanted - options, f'`{" ".join(command)}` cannot reach {sorted(wanted - options)}'


def test_no_command_takes_a_secret():
    """Test a secret is never a command line option, since an option is a shell history entry."""
    forbidden = {'key', 'password', 'secret', 'token', 'app_key', 'username', 'credential'}
    for command in _list_commands(main):
        options = _options(command)
        assert not options & forbidden, f'`{" ".join(command)}` can be handed {sorted(options & forbidden)}'


def test_the_sources_can_be_configured():
    """Test a data source is chosen and configured from the command line, as it is from Python.

    A source is where the data comes from and how it is bought, so a command line that cannot configure one cannot reach
    most of the library.
    """
    options = _options(['dataloader', 'train', 'extract'])
    assert {'stats', 'odds', 'odds_key_env', 'odds_markets', 'odds_regions', 'odds_moments'} <= options
    assert {'aliases'} <= options
