"""Serve the library's capabilities as MCP tools."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cloudpickle
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from ..dataloaders import DataLoader
from ..evaluation import backtest as run_backtest
from ..evaluation import load_bettor, save_bettor
from ._builders import DEFAULT_KEY_ENV, build_bettor, build_dataloader

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
except ModuleNotFoundError as error:
    msg = "The MCP server needs the `mcp` extra. Install it with `pip install 'sports-betting[mcp]'`."
    raise ImportError(msg) from error

server: MCPServer = MCPServer('sportsbet')

Selection = dict[str, Any]


async def _offload[Answer](work: Callable[..., Answer], *args: object) -> Answer:
    """Run the work in a thread, off the tool's event loop, raising its error as one the client is told about.

    The server sends a client the message of a `ToolError` alone, and the name of the tool for any other error.
    """
    try:
        return await asyncio.to_thread(work, *args)
    except Exception as error:
        raise ToolError(str(error)) from error


def _to_records(frame: pd.DataFrame | None) -> list[dict[str, Any]]:
    """Return a frame as records."""
    if frame is None or frame.empty:
        return []
    return [
        {col: (None if pd.isna(value) else value) for col, value in row.items()}
        for row in frame.astype(object).to_dict(orient='records')
    ]


def _build_selection(
    stats: str,
    odds: str | None,
    leagues: list[str] | None,
    divisions: list[int] | None,
    years: list[int] | None,
    odds_key_env: str,
    odds_markets: list[str] | None,
    odds_regions: list[str] | None,
    odds_bookmakers: list[str] | None,
    odds_opening: bool,
    odds_request_interval: float | None,
    aliases: list[str] | None,
) -> Selection:
    """Return what a tool was told about the data to use."""
    return {
        'leagues': leagues,
        'divisions': divisions,
        'years': years,
        'stats': stats,
        'odds': odds,
        'odds_key_env': odds_key_env,
        'odds_markets': odds_markets,
        'odds_regions': odds_regions,
        'odds_bookmakers': odds_bookmakers,
        'odds_opening': odds_opening,
        'odds_request_interval': odds_request_interval,
        'aliases': aliases,
    }


def _save_extraction(path: str, dataloader: DataLoader, X: pd.DataFrame, Y: pd.DataFrame, O: pd.DataFrame) -> None:
    """Write the dataloader and the training data it extracted, so the other tools need not download again."""
    with Path(path).open('wb') as file:
        cloudpickle.dump({'dataloader': dataloader, 'X': X, 'Y': Y, 'O': O}, file)


def _load_extraction(path: str) -> dict[str, Any]:
    """Read the dataloader and the training data `extract_train_data` wrote."""
    with Path(path).open('rb') as file:
        extraction: dict[str, Any] = cloudpickle.load(file)
    return extraction


def _read_available_params(selection: Selection) -> list[dict]:
    """Return what can be selected among the leagues, divisions and years the selection names."""
    dataloader = build_dataloader(**selection)
    if dataloader.stats is None:
        return []
    grids = [{}] if dataloader.param_grid is None else dataloader.param_grid
    grids = grids if isinstance(grids, list) else [grids]
    return [
        params
        for params in dataloader.stats.get_all_params()
        if any(all(params.get(name) in values for name, values in grid.items()) for grid in grids)
    ]


def _read_odds_types(selection: Selection) -> list[str]:
    """Return the odds types a selection carries."""
    dataloader = build_dataloader(**selection)
    dataloader.extract_exploration_data()
    return list(dataloader.odds_types_)


def _extract_train_data(selection: Selection, output: str | None) -> dict[str, Any]:
    """Download the training data, and write it with the dataloader where the other tools can read them."""
    dataloader = build_dataloader(**selection)
    X, Y, O = dataloader.extract_train_data()
    if output is not None:
        _save_extraction(output, dataloader, X, Y, O)
    return {'X': _to_records(X), 'Y': _to_records(Y), 'O': _to_records(O), 'output': output}


def _extract_exploration_data(selection: Selection) -> dict[str, Any]:
    """Return the features on their own, with no targets and no odds."""
    X = build_dataloader(**selection).extract_exploration_data()
    return {'X': _to_records(X)}


def _extract_fixtures_data(dataloader: str) -> dict[str, Any]:
    """Return the games that have not been played yet, from a saved dataloader."""
    X, _, O = _load_extraction(dataloader)['dataloader'].extract_fixtures_data()
    return {'X': _to_records(X), 'O': _to_records(O)}


def _backtest(
    dataloader: str,
    model: str,
    cv: int,
    n_jobs: int,
    verbose: int,
    n_resamples: int,
    confidence_level: float,
    random_state: int | None,
) -> list[dict[str, Any]]:
    """Return the backtesting results of a model on the saved training data."""
    extraction = _load_extraction(dataloader)
    X, Y, O = extraction['X'], extraction['Y'], extraction['O']
    bettor = build_bettor(model)
    results = run_backtest(
        bettor,
        X,
        Y,
        O,
        cv=TimeSeriesSplit(cv),
        n_jobs=n_jobs,
        verbose=verbose,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        random_state=random_state,
    )
    return _to_records(results)


def _fit(dataloader: str, model: str, output: str) -> dict[str, Any]:
    """Fit a model on the saved training data and save it."""
    extraction = _load_extraction(dataloader)
    bettor = build_bettor(model)
    bettor.fit(extraction['X'], extraction['Y'], extraction['O'])
    save_bettor(bettor, output)
    return {'output': output, 'betting_markets': list(bettor.betting_markets_)}


def _bet(dataloader: str, bettor: str) -> list[dict[str, Any]]:
    """Return the value bets of the games that have not been played yet."""
    fitted = load_bettor(bettor)
    X_fix, _, O_fix = _load_extraction(dataloader)['dataloader'].extract_fixtures_data()
    if X_fix.empty or O_fix is None or O_fix.empty:
        return []
    value_bets = pd.DataFrame(fitted.bet(X_fix, O_fix), columns=list(fitted.betting_markets_))
    games = X_fix[['home_team', 'away_team']].reset_index()
    return _to_records(pd.concat([games, value_bets], axis=1))


@server.tool()
async def available_params(
    stats: str,
    odds: str | None = None,
    leagues: list[str] | None = None,
    divisions: list[int] | None = None,
    years: list[int] | None = None,
    odds_key_env: str = DEFAULT_KEY_ENV,
    odds_markets: list[str] | None = None,
    odds_regions: list[str] | None = None,
    odds_bookmakers: list[str] | None = None,
    odds_opening: bool = False,
    odds_request_interval: float | None = None,
    aliases: list[str] | None = None,
) -> list[dict]:
    """Return the leagues, divisions and seasons that can be selected."""
    selection = _build_selection(
        stats,
        odds,
        leagues,
        divisions,
        years,
        odds_key_env,
        odds_markets,
        odds_regions,
        odds_bookmakers,
        odds_opening,
        odds_request_interval,
        aliases,
    )
    result: list[dict] = await _offload(_read_available_params, selection)
    return result


@server.tool()
async def odds_types(
    stats: str,
    odds: str | None = None,
    leagues: list[str] | None = None,
    divisions: list[int] | None = None,
    years: list[int] | None = None,
    odds_key_env: str = DEFAULT_KEY_ENV,
    odds_markets: list[str] | None = None,
    odds_regions: list[str] | None = None,
    odds_bookmakers: list[str] | None = None,
    odds_opening: bool = False,
    odds_request_interval: float | None = None,
    aliases: list[str] | None = None,
) -> list[str]:
    """Return the odds types a selection carries."""
    selection = _build_selection(
        stats,
        odds,
        leagues,
        divisions,
        years,
        odds_key_env,
        odds_markets,
        odds_regions,
        odds_bookmakers,
        odds_opening,
        odds_request_interval,
        aliases,
    )
    result: list[str] = await _offload(_read_odds_types, selection)
    return result


@server.tool()
async def extract_train_data(
    stats: str,
    odds: str | None = None,
    leagues: list[str] | None = None,
    divisions: list[int] | None = None,
    years: list[int] | None = None,
    odds_key_env: str = DEFAULT_KEY_ENV,
    odds_markets: list[str] | None = None,
    odds_regions: list[str] | None = None,
    odds_bookmakers: list[str] | None = None,
    odds_opening: bool = False,
    odds_request_interval: float | None = None,
    aliases: list[str] | None = None,
    odds_type: str | None = None,
    target_event_status: str | None = None,
    target_event_time: str | None = None,
    input_event_status: str | None = None,
    input_event_time: str | None = None,
    output: str | None = None,
) -> dict[str, Any]:
    """Download the training data and save the dataloader to a file.

    The event arguments decide the moment a model bets at, and the default is before the match.
    """
    selection = _build_selection(
        stats,
        odds,
        leagues,
        divisions,
        years,
        odds_key_env,
        odds_markets,
        odds_regions,
        odds_bookmakers,
        odds_opening,
        odds_request_interval,
        aliases,
    )
    selection.update(
        odds_type=odds_type,
        target_event_status=target_event_status,
        target_event_time=target_event_time,
        input_event_status=input_event_status,
        input_event_time=input_event_time,
    )
    result: dict[str, Any] = await _offload(_extract_train_data, selection, output)
    return result


@server.tool()
async def extract_exploration_data(
    stats: str,
    odds: str | None = None,
    leagues: list[str] | None = None,
    divisions: list[int] | None = None,
    years: list[int] | None = None,
    odds_key_env: str = DEFAULT_KEY_ENV,
    odds_markets: list[str] | None = None,
    odds_regions: list[str] | None = None,
    odds_bookmakers: list[str] | None = None,
    odds_opening: bool = False,
    odds_request_interval: float | None = None,
    aliases: list[str] | None = None,
    target_event_status: str | None = None,
    target_event_time: str | None = None,
    input_event_status: str | None = None,
    input_event_time: str | None = None,
) -> dict[str, Any]:
    """Return the features on their own."""
    selection = _build_selection(
        stats,
        odds,
        leagues,
        divisions,
        years,
        odds_key_env,
        odds_markets,
        odds_regions,
        odds_bookmakers,
        odds_opening,
        odds_request_interval,
        aliases,
    )
    selection.update(
        target_event_status=target_event_status,
        target_event_time=target_event_time,
        input_event_status=input_event_status,
        input_event_time=input_event_time,
    )
    result: dict[str, Any] = await _offload(_extract_exploration_data, selection)
    return result


@server.tool()
async def extract_fixtures_data(dataloader: str) -> dict[str, Any]:
    """Return the games that have not been played yet, from a dataloader `extract_train_data` saved.

    They take the shape the training data took.
    """
    result: dict[str, Any] = await _offload(_extract_fixtures_data, dataloader)
    return result


@server.tool()
async def backtest(
    dataloader: str,
    model: str,
    cv: int = 3,
    n_jobs: int = -1,
    verbose: int = 0,
    n_resamples: int = 0,
    confidence_level: float = 0.95,
    random_state: int | None = None,
) -> list[dict[str, Any]]:
    """Return the backtesting results of a betting model on a saved dataloader.

    The model is a scikit-learn estimator written as a Python expression, as in `OddsComparisonBettor(alpha=0.05)`, or
    one built in a file, named by where it lives, as in `models.py:BETTOR`.
    """
    result: list[dict[str, Any]] = await _offload(
        _backtest,
        dataloader,
        model,
        cv,
        n_jobs,
        verbose,
        n_resamples,
        confidence_level,
        random_state,
    )
    return result


@server.tool()
async def fit(dataloader: str, output: str, model: str) -> dict[str, Any]:
    """Fit a model on a saved dataloader and save it.

    The model is a scikit-learn estimator written as a Python expression, as in `OddsComparisonBettor(alpha=0.05)`, or
    one built in a file, named by where it lives, as in `models.py:BETTOR`.
    """
    result: dict[str, Any] = await _offload(_fit, dataloader, model, output)
    return result


@server.tool()
async def bet(dataloader: str, bettor: str) -> list[dict[str, Any]]:
    """Return the value bets of the games that have not been played yet.

    It reads the dataloader `extract_train_data` saved and the model `fit` saved.
    """
    result: list[dict[str, Any]] = await _offload(_bet, dataloader, bettor)
    return result


def run() -> None:
    """Run the server."""
    server.run()
