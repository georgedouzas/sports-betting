"""Tests for the reconciliation of two sources."""

import pandas as pd
import pytest

from sportsbet.sources import resolve_odds

IDENTITY = {'league': 'England', 'division': 1, 'year': 2025, 'event_status': 'preplay', 'event_time': 0}


def _build_matches(stats_pairs: list[tuple[str, str]], odds_pairs: list[tuple[str, str]]) -> tuple[pd.DataFrame, ...]:
    """Return the statistics and odds of one match a day, the two feeds spelling their clubs as given."""
    dates = [pd.Timestamp('2025-08-16', tz='UTC') + pd.Timedelta(days=day) for day in range(len(stats_pairs))]

    def build(pairs: list[tuple[str, str]], **extra: object) -> pd.DataFrame:
        rows = [
            {'date': date, **IDENTITY, 'home_team': home, 'away_team': away, **extra}
            for date, (home, away) in zip(dates, pairs, strict=True)
        ]
        return pd.DataFrame(rows)

    return build(stats_pairs), build(odds_pairs, provider='acme')


def test_resolve_odds_accents_and_suffix_ignored():
    """Test a club spelled with accents and a noise suffix joins the plain spelling."""
    stats, odds = _build_matches([('Atletico Madrid', 'Sevilla')], [('Atlético Madrid CF', 'Sevilla')])
    assert resolve_odds(stats, odds)['home_team'].tolist() == ['Atletico Madrid']


def test_resolve_odds_punctuated_suffix_ignored():
    """Test a club spelled with a punctuated suffix joins the spelling without it."""
    stats, odds = _build_matches([('Manchester United', 'Arsenal')], [('Manchester United F.C.', 'Arsenal')])
    assert resolve_odds(stats, odds)['home_team'].tolist() == ['Manchester United']


def test_resolve_odds_abbreviation_paired():
    """Test an abbreviated club joins the club its words abbreviate best, not a club that only shares a word."""
    stats, odds = _build_matches(
        [('Manchester United', 'Arsenal'), ('Manchester City', 'Arsenal')],
        [('Man United', 'Arsenal'), ('Man City', 'Arsenal')],
    )
    assert resolve_odds(stats, odds)['home_team'].tolist() == ['Manchester United', 'Manchester City']


def test_resolve_odds_full_rosters_paired(stats, odds):
    """Test every club of the test odds sample joins a club of the test statistics sample."""
    resolved = resolve_odds(stats, odds)
    assert len(resolved) == len(odds)
    assert set(resolved['home_team']) | set(resolved['away_team']) <= set(stats['home_team']) | set(stats['away_team'])


def test_resolve_odds_helpers_not_exported():
    """Test only the resolution is public, and the steps it takes are not."""
    with pytest.raises(ImportError):
        from sportsbet.sources import pair_rosters  # noqa: F401, PLC0415


def test_resolve_odds_carries_stats_spelling(stats, odds):
    """Test resolving the odds carries the identity of the statistics, so the two feeds line up on one spelling."""
    resolved = resolve_odds(stats, odds)
    assert len(resolved) == len(odds)
    assert 'Manchester United' not in set(resolved['home_team'])
    assert set(resolved['home_team']) <= set(stats['home_team'])


def test_resolve_odds_drops_unpairable_club(stats, odds):
    """Test resolving the odds drops a club the pairing cannot place rather than attaching a wrong one."""
    unpairable = odds.assign(home_team=odds['home_team'].replace('Manchester United', 'Utd of Manchester'))
    resolved = resolve_odds(stats, unpairable)
    assert 'Man United' not in set(resolved['home_team'])


def test_resolve_odds_bridges_unpairable_club_with_alias(stats, odds):
    """Test resolving the odds bridges a club the pairing cannot place with an alias the user gives."""
    unpairable = odds.assign(home_team=odds['home_team'].replace('Manchester United', 'Utd of Manchester'))
    resolved = resolve_odds(stats, unpairable, {'Utd of Manchester': 'Man United'})
    assert 'Man United' in set(resolved['home_team'])


def _build_meetings(odds_dates: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the statistics of two meetings of one pairing in a season, and odds on the given days."""
    identity = {'league': 'Euroleague', 'division': 1, 'year': 2026, 'event_status': 'preplay', 'event_time': 0}
    teams = {'home_team': 'Olympiacos', 'away_team': 'Real Madrid'}
    kickoffs = ['2025-10-16 19:00', '2026-03-05 19:00']
    stats = pd.DataFrame([{'date': pd.Timestamp(day, tz='UTC'), **identity, **teams} for day in kickoffs])
    odds = pd.DataFrame(
        [
            {'date': pd.Timestamp(day, tz='UTC'), **identity, **teams, 'provider': 'acme', 'moneyline_home_game': price}
            for price, day in enumerate(odds_dates, start=2)
        ],
    )
    return stats, odds


def test_resolve_odds_keeps_each_meeting_of_a_pairing_on_its_own_date():
    """Test a pairing that meets twice in a season gives each game its own odds."""
    stats, odds = _build_meetings(['2025-10-16 18:00', '2026-03-05 20:30'])
    resolved = resolve_odds(stats, odds)
    dates = resolved.set_index('moneyline_home_game')['date']
    assert dates[2] == pd.Timestamp('2025-10-16 19:00', tz='UTC')
    assert dates[3] == pd.Timestamp('2026-03-05 19:00', tz='UTC')


def test_resolve_odds_drops_odds_far_from_any_kickoff():
    """Test odds whose pairing has no kick-off within 36 hours belong to no known game and are dropped."""
    stats, odds = _build_meetings(['2025-10-19 19:00'])
    assert resolve_odds(stats, odds).empty


def test_resolve_odds_pairs_the_clippers_with_no_alias_from_the_user():
    """Test the Odds API's `Los Angeles Clippers` joins ESPN's `LA Clippers`, which the pairing alone cannot place."""
    identity = {'league': 'NBA', 'division': 1, 'year': 2027, 'event_status': 'preplay', 'event_time': 0}
    date = pd.Timestamp('2026-11-15 03:30', tz='UTC')
    stats = pd.DataFrame([{'date': date, **identity, 'home_team': 'LA Clippers', 'away_team': 'Los Angeles Lakers'}])
    odds = stats.assign(home_team='Los Angeles Clippers', provider='acme', moneyline_home_game=1.9)
    resolved = resolve_odds(stats, odds)
    assert resolved['home_team'].tolist() == ['LA Clippers']
