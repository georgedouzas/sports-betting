"""Tests for the statistics source backed by the EuroLeague's official API.

Most tests exercise the transform against a payload shaped like the real response. One reads a small recorded sample of
the completed 2025-26 season, so the transform is also proven on what the API really returns.
"""

import json
from pathlib import Path

import pandas as pd

from sportsbet.core import is_market
from sportsbet.sources import RawPayload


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


def _payloads(euroleague, content=GAMES):
    """Build the payload of a season the source declared."""
    item = euroleague.list_required_items([{'league': 'Euroleague', 'division': 1, 'year': 2025}])[0]
    return [RawPayload(item=item, content=content)]


def test_read_catalogue_from_api(euroleague):
    """Test the seasons are read from the competition, never fabricated from a range of years."""
    payloads = [RawPayload(item=euroleague.list_index_items()[0], content=SEASONS)]
    assert euroleague.read_catalogue(payloads) == [
        {'league': 'Euroleague', 'division': 1, 'year': 2024},
        {'league': 'Euroleague', 'division': 1, 'year': 2025},
    ]


def test_read_catalogue_names_season_by_end_year(euroleague):
    """Test the API's `E2024` is the 2024-25 season, so the library calls it 2025."""
    payloads = [RawPayload(item=euroleague.list_index_items()[0], content=SEASONS)]
    assert {params['year'] for params in euroleague.read_catalogue(payloads)} == {2024, 2025}


def test_list_required_items_one_request_per_season(euroleague):
    """Test a season comes back in a single response, so it costs one request rather than one per round."""
    items = euroleague.list_required_items([{'league': 'Euroleague', 'division': 1, 'year': 2025}])
    assert len(items) == 1
    assert 'seasons/E2024/games' in items[0].url


def test_to_snapshots_tipoff_in_utc(euroleague):
    """Test the tip-off is the instant the API gives in UTC, not the one it gives in its own time."""
    snapshots = euroleague.to_snapshots(_payloads(euroleague))
    tipoffs = snapshots.set_index('home_team')['date']
    assert tipoffs['Anadolu Efes Istanbul'].iloc[0] == pd.Timestamp('2024-10-03 16:30')
    assert tipoffs['Alba Berlin'].iloc[0] == pd.Timestamp('2024-10-03 16:45')


def test_to_snapshots_played_game_carries_result(euroleague):
    """Test a played game becomes a post-play snapshot with its final score."""
    snapshots = euroleague.to_snapshots(_payloads(euroleague))
    postplay = snapshots[snapshots['event_status'] == 'postplay'].set_index('home_team')
    assert postplay.loc['Alba Berlin', 'home_score'] == HOME_POINTS
    assert postplay.loc['Alba Berlin', 'away_score'] == AWAY_POINTS
    assert postplay.loc['Alba Berlin', ['home_score_4q', 'home_score_ot']].tolist() == [14, 0]


def test_to_snapshots_sums_extra_periods(euroleague):
    """Test the extra periods are summed as overtime."""
    game = _game(1, '2024-10-03T16:45:00Z', 'Alba Berlin', 'Zalgiris Kaunas', 98, 96, played=True)
    game['local']['partials'] = _partials([20, 20, 20, 20], {'1': 8, '2': 10})
    game['road']['partials'] = _partials([20, 20, 20, 20], {'1': 8, '2': 8})
    snapshots = euroleague.to_snapshots(_payloads(euroleague, json.dumps({'data': [game]}).encode()))
    postplay = snapshots.query('event_status == "postplay"')
    assert postplay[['home_score_ot', 'away_score_ot']].iloc[0].tolist() == [OVERTIME_POINTS, 16]


def test_to_snapshots_unplayed_game_only_preplay(euroleague):
    """Test an unplayed game gets a pre-play snapshot and nothing else, so it never becomes a training row."""
    snapshots = euroleague.to_snapshots(_payloads(euroleague))
    assert len(snapshots) == SNAPSHOTS
    unplayed = snapshots[(snapshots['home_team'] == 'Alba Berlin') & (snapshots['away_team'] == 'Zalgiris Kaunas')]
    assert set(unplayed['event_status']) == {'preplay'}


def test_to_snapshots_carries_no_market_column(euroleague):
    """Test the statistics carry scores and no market, which the dataloader settles."""
    assert not [col for col in euroleague.to_snapshots(_payloads(euroleague)).columns if is_market(col)]


def test_to_snapshots_form_excludes_own_game(euroleague):
    """Test the form is what a team had done before a game, shifted so it can never contain the game's own result."""
    snapshots = euroleague.to_snapshots(_payloads(euroleague))
    preplay = snapshots[snapshots['event_status'] == 'preplay'].sort_values('date')
    first = preplay.iloc[0]
    assert pd.isna(first['home_points_for_avg'])

    later = preplay[preplay['home_team'] == 'Panathinaikos Athens'].iloc[0]
    assert later['home_points_for_avg'] == FORM_POINTS
    assert later['home_wins_avg'] == 1


SAMPLE = Path(__file__).parents[1] / 'samples' / 'euroleague_2026.json'
SAMPLE_GAMES = 21
SAMPLE_TEAMS = 20


def test_to_snapshots_recorded_season_offline(euroleague):
    """Test the first two rounds and the final of the 2025-26 season, as the API returned them, become snapshots."""
    item = euroleague.list_required_items([{'league': 'Euroleague', 'division': 1, 'year': 2026}])[0]
    snapshots = euroleague.to_snapshots([RawPayload(item=item, content=SAMPLE.read_bytes())])
    assert snapshots['event_status'].value_counts().to_dict() == {'preplay': SAMPLE_GAMES, 'postplay': SAMPLE_GAMES}
    assert len(set(snapshots['home_team']) | set(snapshots['away_team'])) == SAMPLE_TEAMS
    postplay = snapshots[snapshots['event_status'] == 'postplay']
    quarters = [f'home_score_{quarter}q' for quarter in range(1, 5)]
    assert (postplay[quarters].sum(axis=1) + postplay['home_score_ot'] == postplay['home_score']).all()
    final = postplay.sort_values('date').iloc[-1]
    assert (final['home_team'], final['away_team']) == ('Olympiacos Piraeus', 'Real Madrid')
    assert final['home_score'] > final['away_score']
