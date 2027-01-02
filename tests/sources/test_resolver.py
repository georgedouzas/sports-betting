"""Tests for the reconciliation of two sources."""

import pandas as pd

from sportsbet.sources import resolve_odds


def _build_one_match_stats_odds(
    stats_pairs: list[tuple[str, str]],
    odds_pairs: list[tuple[str, str]],
) -> tuple[pd.DataFrame, ...]:
    """Return the statistics and odds of one match."""
    identity = {'league': 'England', 'division': 1, 'year': 2025, 'event_status': 'preplay', 'event_time': 0}
    dates = [pd.Timestamp('2025-08-16', tz='UTC') + pd.Timedelta(days=day) for day in range(len(stats_pairs))]
    stats = pd.DataFrame(
        [
            {'date': date, **identity, 'home_team': home, 'away_team': away}
            for date, (home, away) in zip(dates, stats_pairs, strict=True)
        ],
    )
    odds = pd.DataFrame(
        [
            {'date': date, **identity, 'home_team': home, 'away_team': away, 'provider': 'acme'}
            for date, (home, away) in zip(dates, odds_pairs, strict=True)
        ],
    )
    return stats, odds


def _build_two_matches_stats_odds(odds_dates: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the statistics of two meetings of one pairing, and odds on the given days."""
    identity = {'league': 'EuroLeague', 'division': 1, 'year': 2026, 'event_status': 'preplay', 'event_time': 0}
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


def _check_resolved_to_stats(
    stats: pd.DataFrame,
    odds: pd.DataFrame,
    aliases: dict[str, str] | None = None,
    kept: pd.Series | None = None,
) -> None:
    """Check the kept odds keep their columns and values, each taking the identity of a nearby statistics match."""
    resolved = resolve_odds(stats, odds, aliases)
    kept_odds = odds if kept is None else odds[kept].reset_index(drop=True)
    identity_cols = ['league', 'division', 'year', 'date', 'home_team', 'away_team']
    other_cols = [col for col in odds.columns if col not in identity_cols]
    stats_matches = set(stats[identity_cols].itertuples(index=False))
    resolved_matches = set(resolved[identity_cols].itertuples(index=False))
    hours_apart = (resolved['date'] - kept_odds['date']).abs() / pd.Timedelta(hours=1)
    max_hours_apart = 36
    pd.testing.assert_index_equal(resolved.columns, odds.columns)
    pd.testing.assert_frame_equal(resolved[other_cols], kept_odds[other_cols])
    assert resolved_matches <= stats_matches
    assert all(hours_apart <= max_hours_apart)


def test_resolve_odds_accents_and_suffix_ignored():
    """Test a club spelled with accents and a noise suffix joins the plain spelling."""
    stats, odds = _build_one_match_stats_odds([('Atletico Madrid', 'Sevilla')], [('Atlético Madrid CF', 'Sevilla')])
    _check_resolved_to_stats(stats, odds)


def test_resolve_odds_punctuated_suffix_ignored():
    """Test a club spelled with a punctuated suffix joins the spelling without it."""
    stats, odds = _build_one_match_stats_odds(
        [('Manchester United', 'Arsenal')],
        [('Manchester United F.C.', 'Arsenal')],
    )
    _check_resolved_to_stats(stats, odds)


def test_resolve_odds_abbreviation_paired():
    """Test an abbreviated club joins the club its words abbreviate best, not a club that only shares a word."""
    stats, odds = _build_one_match_stats_odds(
        [('Manchester United', 'Arsenal'), ('Manchester City', 'Arsenal')],
        [('Man United', 'Arsenal'), ('Man City', 'Arsenal')],
    )
    _check_resolved_to_stats(stats, odds)


def test_resolve_odds_carries_stats_spelling(stats, odds):
    """Test resolving the odds carries the identity of the statistics, so the two feeds line up on one spelling."""
    _check_resolved_to_stats(stats, odds)


def test_resolve_odds_drops_unpairable_club():
    """Test resolving the odds drops a club neither its spelling nor two of its fixtures place."""
    stats, odds = _build_one_match_stats_odds([('Man United', 'Arsenal')], [('Utd of Manchester', 'Arsenal')])
    _check_resolved_to_stats(stats, odds, kept=pd.Series([False]))


def test_resolve_odds_bridges_unpairable_club_with_alias():
    """Test resolving the odds bridges a club the pairing cannot place with an alias the user gives."""
    stats, odds = _build_one_match_stats_odds([('Man United', 'Arsenal')], [('Utd of Manchester', 'Arsenal')])
    _check_resolved_to_stats(stats, odds, {'Utd of Manchester': 'Man United'})


def test_resolve_odds_pairs_unplaced_club_through_two_fixtures():
    """Test a club whose only spelling the pairing cannot place pairs when two of its fixtures meet it alone."""
    stats, odds = _build_one_match_stats_odds(
        [('Paris SG', 'Lyon'), ('Marseille', 'Paris SG')],
        [('Paris Saint-Germain', 'Lyon'), ('Marseille', 'Paris Saint-Germain')],
    )
    _check_resolved_to_stats(stats, odds)
    assert resolve_odds(stats, odds)['home_team'].tolist() == ['Paris SG', 'Marseille']


def test_resolve_odds_keeps_each_meeting_of_a_pairing_on_its_own_date():
    """Test a pairing that meets twice in a season gives each game its own odds."""
    stats, odds = _build_two_matches_stats_odds(['2025-10-16 18:00', '2026-03-05 20:30'])
    _check_resolved_to_stats(stats, odds)


def test_resolve_odds_drops_odds_far_from_any_kickoff():
    """Test odds whose pairing has no kick-off within 36 hours belong to no known game and are dropped."""
    stats, odds = _build_two_matches_stats_odds(['2025-10-19 19:00'])
    _check_resolved_to_stats(stats, odds, kept=pd.Series([False]))


def test_resolve_odds_pairs_the_clippers_with_no_alias_from_the_user():
    """Test the Odds API's `Los Angeles Clippers` joins ESPN's `LA Clippers`, which the pairing alone cannot place."""
    identity = {'league': 'NBA', 'division': 1, 'year': 2027, 'event_status': 'preplay', 'event_time': 0}
    date = pd.Timestamp('2026-11-15 03:30', tz='UTC')
    stats = pd.DataFrame([{'date': date, **identity, 'home_team': 'LA Clippers', 'away_team': 'Los Angeles Lakers'}])
    odds = stats.assign(home_team='Los Angeles Clippers', provider='acme', moneyline_home_game=1.9)
    _check_resolved_to_stats(stats, odds)


def test_resolve_odds_pairs_second_spelling_through_fixtures():
    """Test a club spelled two ways in a season pairs both spellings through the fixtures of the statistics."""
    stats, odds = _build_one_match_stats_odds(
        [('QPR', 'Watford'), ('Watford', 'QPR')],
        [('Queens Park Rangers', 'Watford'), ('Watford', 'QPR')],
    )
    _check_resolved_to_stats(stats, odds)
    assert resolve_odds(stats, odds)['home_team'].tolist() == ['QPR', 'Watford']


def test_resolve_odds_match_listed_under_two_spellings_has_one_row():
    """Test a match the odds list twice keeps the prices listed nearest to its kick-off, once per provider."""
    stats, odds = _build_two_matches_stats_odds(['2025-10-16 19:00', '2025-10-16 19:01'])
    odds.loc[1, 'home_team'] = 'Olympiacos BC'
    resolved = resolve_odds(stats, odds)
    assert resolved['moneyline_home_game'].tolist() == [2]
    both_providers = resolve_odds(stats, odds.assign(provider=['acme', 'zenith']))
    assert both_providers['moneyline_home_game'].tolist() == [2, 3]


def test_resolve_odds_spelling_meeting_two_clubs_unpaired():
    """Test a left-over spelling whose fixtures meet two placed clubs pairs with neither."""
    stats, odds = _build_one_match_stats_odds(
        [('Dundee', 'Celtic'), ('Dundee United', 'Celtic'), ('Dundee', 'Hearts'), ('Dundee United', 'Hearts')],
        [('Dundee Ftbl', 'Celtic'), ('Dundee Ftbl', 'Celtic'), ('Dundee', 'Hearts'), ('Dundee United', 'Hearts')],
    )
    _check_resolved_to_stats(stats, odds, kept=pd.Series([False, False, True, True]))
