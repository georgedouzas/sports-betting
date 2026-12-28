"""Tests for the statistics source backed by the EuroLeague's official API.

Most tests exercise the transform against a payload shaped like the real response. One reads a small recorded sample of
the completed 2025-26 season, so the transform is also proven on what the API really returns.
"""

import json
from pathlib import Path

import pandas as pd

from sportsbet.core import QUARTERS, is_market
from sportsbet.sources import Item


def _game(code, utc, home, away, home_points, away_points, *, played, partials=None):
    """Build a game the way the API returns one, its quarters split evenly unless they are given."""
    home_partials, away_partials = partials or ([home_points / 4] * 4, [away_points / 4] * 4)
    return {
        'gameCode': code,
        'utcDate': utc,
        'played': played,
        'local': {'club': {'name': home}, 'score': home_points, 'partials': _partials(home_partials)},
        'road': {'club': {'name': away}, 'score': away_points, 'partials': _partials(away_partials)},
    }


def _partials(points, extra=None):
    """Build the partials of a side the way the API returns them."""
    return {
        **{f'partials{quarter}': value for quarter, value in enumerate(points, start=1)},
        'extraPeriods': extra or {},
    }


SNAPSHOTS = 7
HOME_POINTS = 77
AWAY_POINTS = 87
FORM_POINTS = 87
OVERTIME_POINTS = 18
LATEST_POINTS = 110
SEASONS = json.dumps({'data': [{'code': 'E2024', 'year': 2024}, {'code': 'E2023', 'year': 2023}]}).encode()
GAMES = json.dumps(
    {
        'data': [
            _game(
                1,
                '2024-10-03T16:45:00Z',
                'Alba Berlin',
                'Panathinaikos Athens',
                77,
                87,
                played=True,
                partials=([20, 21, 22, 14], [25, 20, 22, 20]),
            ),
            _game(2, '2024-10-03T16:30:00Z', 'Anadolu Efes Istanbul', 'Zalgiris Kaunas', 90, 80, played=True),
            _game(3, '2024-10-10T18:00:00Z', 'Panathinaikos Athens', 'Anadolu Efes Istanbul', 95, 85, played=True),
            _game(4, '2024-12-26T18:00:00Z', 'Alba Berlin', 'Zalgiris Kaunas', 0, 0, played=False),
        ],
    },
).encode()


MODULE = 'sportsbet.sources._stats._euroleague'


def _get_items(euroleague, serve):
    """Return the items of the source, its list of seasons answered from the recorded one."""
    serve(MODULE, lambda url: SEASONS)
    return euroleague.get_items()


def _read(euroleague, serve, content=GAMES, year=2025):
    """Return the data of a season, answered with the given games."""
    item = next(item for item in _get_items(euroleague, serve) if item.params['year'] == year)
    serve(MODULE, lambda url: content)
    return euroleague.get_data(items=[item])


SAMPLE = Path(__file__).parents[1] / 'samples' / 'euroleague_2026.json'

SAMPLE_GAMES = 21

SAMPLE_TEAMS = 20

SEASON_2026 = {'league': 'EuroLeague', 'division': 1, 'year': 2026}


def test_get_items_seasons_from_api(euroleague, serve):
    """Test the seasons are read from the competition, never fabricated from a range of years."""
    assert [item.params for item in _get_items(euroleague, serve)] == [
        {'league': 'EuroLeague', 'division': 1, 'year': 2024},
        {'league': 'EuroLeague', 'division': 1, 'year': 2025},
    ]


def test_get_items_names_season_by_end_year(euroleague, serve):
    """Test the API's `E2024` is the 2024-25 season, so the library calls it 2025."""
    year = 2025
    item = next(item for item in _get_items(euroleague, serve) if item.params['year'] == year)
    assert 'seasons/E2024/games' in item.url


def test_get_items_one_request_per_season(euroleague, serve):
    """Test a season comes back in a single response, so it costs one request rather than one per round."""
    year = 2025
    items = [item for item in _get_items(euroleague, serve) if item.params['year'] == year]
    assert len(items) == 1


def test_get_data_tipoff_in_utc(euroleague, serve):
    """Test the tip-off is the instant the API gives in UTC, not the one it gives in its own time."""
    snapshots = _read(euroleague, serve)
    tipoffs = snapshots.set_index('home_team')['date']
    assert tipoffs['Anadolu Efes Istanbul'].iloc[0] == pd.Timestamp('2024-10-03 16:30', tz='UTC')
    assert tipoffs['Alba Berlin'].iloc[0] == pd.Timestamp('2024-10-03 16:45', tz='UTC')


def test_get_data_played_game_carries_result(euroleague, serve):
    """Test a played game becomes a post-play snapshot with its final score."""
    snapshots = _read(euroleague, serve)
    postplay = snapshots[snapshots['event_status'] == 'postplay'].set_index('home_team')
    assert postplay.loc['Alba Berlin', 'home_score'] == HOME_POINTS
    assert postplay.loc['Alba Berlin', 'away_score'] == AWAY_POINTS
    assert postplay.loc['Alba Berlin', ['home_score_fourth_quarter', 'home_score_overtime']].tolist() == [14, 0]


def test_get_data_sums_extra_periods(euroleague, serve):
    """Test the extra periods are summed as overtime."""
    game = _game(1, '2024-10-03T16:45:00Z', 'Alba Berlin', 'Zalgiris Kaunas', 98, 96, played=True)
    game['local']['partials'] = _partials([20, 20, 20, 20], {'1': 8, '2': 10})
    game['road']['partials'] = _partials([20, 20, 20, 20], {'1': 8, '2': 8})
    snapshots = _read(euroleague, serve, json.dumps({'data': [game]}).encode())
    postplay = snapshots.query('event_status == "postplay"')
    assert postplay[['home_score_overtime', 'away_score_overtime']].iloc[0].tolist() == [OVERTIME_POINTS, 16]


def test_get_data_unplayed_game_only_preplay(euroleague, serve):
    """Test an unplayed game gets a pre-play snapshot and nothing else, so it never becomes a training row."""
    snapshots = _read(euroleague, serve)
    assert len(snapshots) == SNAPSHOTS
    unplayed = snapshots[(snapshots['home_team'] == 'Alba Berlin') & (snapshots['away_team'] == 'Zalgiris Kaunas')]
    assert set(unplayed['event_status']) == {'preplay'}


def test_get_data_carries_no_market_column(euroleague, serve):
    """Test the statistics carry scores and no market, which the dataloader settles."""
    assert not [col for col in _read(euroleague, serve).columns if is_market(col)]


def test_get_data_form_excludes_own_game(euroleague, serve):
    """Test the form is what a team had done before a game, shifted so it can never contain the game's own result."""
    snapshots = _read(euroleague, serve)
    preplay = snapshots[snapshots['event_status'] == 'preplay'].sort_values('date')
    first = preplay.iloc[0]
    assert pd.isna(first['home_score_for_avg'])

    later = preplay[preplay['home_team'] == 'Panathinaikos Athens'].iloc[0]
    assert later['home_score_for_avg'] == FORM_POINTS
    assert later['home_wins_avg'] == 1


def test_get_data_form_on_every_moment(euroleague, serve):
    """Test the post-play row of a completed game carries the form the game had before it started."""
    snapshots = _read(euroleague, serve)
    preplay = snapshots[snapshots['event_status'] == 'preplay'].sort_values('date')
    later = preplay[preplay['home_team'] == 'Panathinaikos Athens'].iloc[0]
    game = snapshots[snapshots['date'].eq(later['date']) & snapshots['home_team'].eq('Panathinaikos Athens')]
    assert game.set_index('event_status')['home_score_for_avg'].to_dict() == {
        'preplay': FORM_POINTS,
        'postplay': FORM_POINTS,
    }


def test_get_data_recorded_season_offline(euroleague, serve):
    """Test the first two rounds and the final of the 2025-26 season, as the API returned them, become snapshots."""
    serve(MODULE, lambda url: SAMPLE.read_bytes())
    item = Item(url='https://api-live.euroleague.net/v2/competitions/E/seasons/E2025/games', params=SEASON_2026)
    snapshots = euroleague.get_data(items=[item])
    assert snapshots['event_status'].value_counts().to_dict() == {'preplay': SAMPLE_GAMES, 'postplay': SAMPLE_GAMES}
    assert len(set(snapshots['home_team']) | set(snapshots['away_team'])) == SAMPLE_TEAMS
    postplay = snapshots[snapshots['event_status'] == 'postplay']
    quarters = [f'home_score_{quarter}' for quarter in QUARTERS]
    assert (postplay[quarters].sum(axis=1) + postplay['home_score_overtime'] == postplay['home_score']).all()
    final = postplay.sort_values('date').iloc[-1]
    assert (final['home_team'], final['away_team']) == ('Olympiacos Piraeus', 'Real Madrid')
    assert final['home_score'] > final['away_score']


def test_get_data_postponed_game_takes_no_place_in_last_three(euroleague, serve):
    """Test the last three of a team are its last three played games, a postponed game left out of the window."""
    games = [
        _game(1, '2024-10-03T18:00:00Z', 'Alba Berlin', 'Zalgiris Kaunas', 100, 90, played=True),
        _game(2, '2024-10-10T18:00:00Z', 'Alba Berlin', 'Zalgiris Kaunas', 110, 90, played=True),
        _game(3, '2024-10-17T18:00:00Z', 'Alba Berlin', 'Zalgiris Kaunas', 0, 0, played=False),
        _game(4, '2024-10-24T18:00:00Z', 'Alba Berlin', 'Zalgiris Kaunas', 120, 90, played=True),
        _game(5, '2024-10-31T18:00:00Z', 'Alba Berlin', 'Zalgiris Kaunas', 0, 0, played=False),
    ]
    snapshots = _read(euroleague, serve, json.dumps({'data': games}).encode())
    last = snapshots[snapshots['event_status'] == 'preplay'].sort_values('date').iloc[-1]
    assert last['home_score_for_latest_avg'] == LATEST_POINTS
