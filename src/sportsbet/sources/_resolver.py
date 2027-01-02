"""Pair the odds of one feed to the matches of another when the two name their clubs differently."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import re
import unicodedata

import pandas as pd

from ..core import ALIASES, GROUPS_COLS, MATCH_COLS, TEAMS_COLS

KICKOFF_TOLERANCE = pd.Timedelta('36h')
MIN_FIXTURES = 2


def _normalize_team_name(name: str) -> str:
    """Return a team name in lower case, without accents, punctuation or noise words."""
    text = unicodedata.normalize('NFKD', str(name))
    text = ''.join(character for character in text if not unicodedata.combining(character))
    text = re.sub(r'[^a-z0-9 ]', '', text.lower())
    noise = {'fc', 'afc', 'cf', 'sc', 'ac', 'as', 'ss', 'us', 'if', 'bk', 'club', 'the'}
    tokens = [token for token in text.split() if token not in noise]
    return ' '.join(tokens)


def _count_common_prefix(one: str, other: str) -> int:
    """Return how many characters two strings begin with in common."""
    common = 0
    for character, candidate in zip(one, other, strict=False):
        if character != candidate:
            break
        common += 1
    return common


def _measure_names_similarity(one: str, other: str) -> float:
    """Return how alike two names are, in `[0.0, 1.0]`, by the tokens they begin with in common."""
    tokens, others = sorted([one.split(), other.split()], key=len)
    if not tokens or not others:
        return 0.0
    total = 0.0
    min_prefix = 3
    for token in tokens:
        scores = [
            _count_common_prefix(token, candidate) / min(len(token), len(candidate))
            for candidate in others
            if _count_common_prefix(token, candidate) >= min_prefix
        ]
        total += max(scores, default=0.0)
    return total / len(tokens)


def _pair_rosters(
    normalized_stats_names: set[str],
    normalized_odds_names: set[str],
) -> tuple[dict[str, str], set[str], set[str]]:
    """Return the odds names paired to the stats names, and the names left unpaired on each side."""
    matched = {name: name for name in normalized_odds_names & normalized_stats_names}
    unpaired_odds = normalized_odds_names - set(matched)
    unpaired_stats = normalized_stats_names - set(matched.values())
    candidates = []
    for name in unpaired_odds:
        scores = sorted(((_measure_names_similarity(name, other), other) for other in unpaired_stats), reverse=True)
        if not scores:
            break
        best, runner_up = scores[0], (scores[1] if len(scores) > 1 else (0.0, ''))
        candidates.append((best[0], best[0] - runner_up[0], name, best[1]))
    min_similarity = 0.6
    min_margin = 0.15
    for score, margin, name, other in sorted(candidates, reverse=True):
        if name not in unpaired_odds or other not in unpaired_stats:
            continue
        alone = len(unpaired_odds) == 1 and len(unpaired_stats) == 1
        if score >= min_similarity and (margin >= min_margin or alone):
            matched[name] = other
            unpaired_odds.discard(name)
            unpaired_stats.discard(other)
    return matched, unpaired_odds, unpaired_stats


def _build_roster(data: pd.DataFrame) -> dict[str, str]:
    """Return the clubs of a frame, keyed by their normalized name and valued by how they are written."""
    return {_normalize_team_name(name): name for col in TEAMS_COLS for name in data[col]}


def _normalize_identity(data: pd.DataFrame, mapping: dict | None = None) -> pd.DataFrame:
    """Return the match columns with the team names normalized, and remapped per league and season when mapped."""
    identity = data[MATCH_COLS].copy()
    for col in TEAMS_COLS:
        identity[col] = identity[col].map(_normalize_team_name)
    if mapping is None:
        return identity
    keys = list(zip(*[data[col] for col in GROUPS_COLS], strict=True))
    for col in TEAMS_COLS:
        identity[col] = [mapping.get(key, {}).get(name, name) for key, name in zip(keys, identity[col], strict=True)]
    return identity


def _convert_kickoff(dates: pd.Series) -> pd.Series:
    """Return the kick-offs as UTC instants of one resolution, so the two sources can be joined on them."""
    return pd.to_datetime(dates, utc=True).astype('datetime64[ns, UTC]')


def _build_fixtures(data: pd.DataFrame, given: dict[str, str] | None = None) -> pd.DataFrame:
    """Return the teams of each match normalized, through the aliases when given, with the kick-off."""
    fixtures = pd.DataFrame({col: data[col].map(_normalize_team_name) for col in TEAMS_COLS})
    if given:
        fixtures = fixtures.replace(given)
    return fixtures.assign(kickoff=_convert_kickoff(data['date']).to_numpy())


def _find_fixture_clubs(
    name: str,
    odds_fixtures: pd.DataFrame,
    stats_fixtures: pd.DataFrame,
    paired: dict[str, str],
) -> list[str]:
    """Return the statistics clubs each fixture of an odds name with a paired opponent meets, once per fixture."""
    clubs: list[str] = []
    for side, other in (TEAMS_COLS, TEAMS_COLS[::-1]):
        rows = odds_fixtures[(odds_fixtures[side] == name) & odds_fixtures[other].isin(paired)]
        for opponent, kickoff in zip(rows[other], rows['kickoff'], strict=True):
            near = (stats_fixtures['kickoff'] - kickoff).abs() <= KICKOFF_TOLERANCE
            clubs.extend(set(stats_fixtures.loc[near & (stats_fixtures[other] == paired[opponent]), side]))
    return clubs


def _pair_spelling(
    leftover: set[str],
    odds_fixtures: pd.DataFrame,
    stats_fixtures: pd.DataFrame,
    paired: dict[str, str],
) -> tuple[str, str] | None:
    """Return a left-over odds name and the one club its fixtures meet, a club nobody placed taking two of them."""
    placed = set(paired.values())
    for name in sorted(leftover):
        clubs = _find_fixture_clubs(name, odds_fixtures, stats_fixtures, paired)
        if len(set(clubs)) != 1:
            continue
        club = clubs[0]
        if club in placed or len(clubs) >= MIN_FIXTURES:
            return name, club
    return None


def _pair_spellings(paired: dict[str, str], odds_fixtures: pd.DataFrame, stats_fixtures: pd.DataFrame) -> dict:
    """Return the pairing with the left-over odds names paired through their fixtures, until none pairs."""
    paired = dict(paired)
    leftover = {name for col in TEAMS_COLS for name in odds_fixtures[col]} - set(paired)
    while spelling := _pair_spelling(leftover, odds_fixtures, stats_fixtures, paired):
        name, club = spelling
        paired[name] = club
        leftover.discard(name)
    return paired


def _map_odds_names(stats: pd.DataFrame, odds: pd.DataFrame, aliases: dict[str, str]) -> dict:
    """Return, per league and season, the odds names mapped to the statistics names."""
    given = {_normalize_team_name(name): _normalize_team_name(alias) for name, alias in aliases.items()}
    mapping: dict = {}
    for key, odds_group in odds.groupby(GROUPS_COLS):
        stats_group = stats[(stats[GROUPS_COLS] == pd.Series(key, index=GROUPS_COLS)).all(axis=1)]
        if stats_group.empty:
            continue
        stats_names = set(_build_roster(stats_group))
        odds_names = {given.get(name, name) for name in _build_roster(odds_group)}
        paired, _, _ = _pair_rosters(stats_names, odds_names)
        paired = _pair_spellings(paired, _build_fixtures(odds_group, given), _build_fixtures(stats_group))
        mapping[key] = {**given, **paired}
    return mapping


def resolve_odds(
    stats: pd.DataFrame,
    odds: pd.DataFrame,
    aliases: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Return the odds with the identity of the matches they belong to.

    Args:
        stats:
            The long statistics snapshots, which say which matches exist.

        odds:
            The long odds snapshots.

        aliases:
            The team names of the odds source, mapped to the names of the statistics source, for the clubs the pairing
            leaves over.

    Returns:
        odds:
            The odds carrying the identity of the statistics.

    Examples:
        >>> import pandas as pd
        >>> from sportsbet.sources import resolve_odds
        >>> identity = {'league': 'England', 'division': 1, 'year': 2025}
        >>> moment = {'event_status': 'preplay', 'event_time': pd.Timedelta(0)}
        >>> stats = pd.DataFrame([
        ...     {'date': pd.Timestamp('2025-08-16', tz='UTC'), **identity, **moment,
        ...      'home_team': 'Man United', 'away_team': 'Arsenal'},
        ... ])
        >>> odds = pd.DataFrame([
        ...     {'date': pd.Timestamp('2025-08-16', tz='UTC'), **identity, **moment,
        ...      'home_team': 'Manchester United', 'away_team': 'Arsenal',
        ...      'provider': 'acme', 'moneyline_home_regulation': 1.8},
        ... ])
        >>> paired = resolve_odds(stats, odds)
        >>> # The odds carry the identity of the statistics, so `Manchester United` becomes `Man United`.
        >>> paired[['home_team', 'away_team', 'moneyline_home_regulation']].to_dict('records')
        [{'home_team': 'Man United', 'away_team': 'Arsenal', 'moneyline_home_regulation': 1.8}]
        >>> # A club the pairing cannot place is named, and can be given as an alias.
        >>> paired = resolve_odds(stats, odds.assign(home_team='Utd of Manchester'),
        ...                  aliases={'Utd of Manchester': 'Man United'})
        >>> len(paired)
        1
        >>> # A pairing that meets twice keeps each game's odds on that game, the nearest kick-off within 36 hours.
        >>> rematch = pd.Timestamp('2026-03-05', tz='UTC')
        >>> stats = pd.concat([stats, stats.assign(date=rematch)], ignore_index=True)
        >>> odds = pd.concat([odds, odds.assign(date=rematch, moneyline_home_regulation=2.1)], ignore_index=True)
        >>> resolved = resolve_odds(stats, odds)
        >>> resolved['date'].dt.strftime('%Y-%m-%d').tolist(), resolved['moneyline_home_regulation'].tolist()
        (['2025-08-16', '2026-03-05'], [1.8, 2.1])
    """
    mapping = _map_odds_names(stats, odds, {**ALIASES, **(aliases or {})})
    matches = stats[[*MATCH_COLS, 'date']].drop_duplicates()
    canonical = _normalize_identity(matches).assign(
        kickoff=_convert_kickoff(matches['date']).to_numpy(),
        date_=matches['date'].to_numpy(),
        home_team_=matches['home_team'].to_numpy(),
        away_team_=matches['away_team'].to_numpy(),
    )
    resolved = odds.assign(
        **{col: _normalize_identity(odds, mapping)[col] for col in MATCH_COLS},
        kickoff=_convert_kickoff(odds['date']),
        order_=range(len(odds)),
    )
    resolved = pd.merge_asof(
        resolved[resolved['kickoff'].notna()].sort_values('kickoff'),
        canonical.sort_values('kickoff'),
        on='kickoff',
        by=MATCH_COLS,
        direction='nearest',
        tolerance=KICKOFF_TOLERANCE,
    )

    found = resolved['date_'].notna()
    resolved = (
        resolved[found.to_numpy()]
        .assign(gap_=lambda rows: (rows['kickoff'] - _convert_kickoff(rows['date_'])).abs())
        .sort_values(['gap_', 'order_'], ascending=[True, False])
        .drop_duplicates([*MATCH_COLS, 'date_', 'provider', 'event_status', 'event_time'])
        .sort_values('order_')
        .reset_index(drop=True)
    )
    resolved['date'] = resolved.pop('date_')
    resolved['home_team'] = resolved.pop('home_team_')
    resolved['away_team'] = resolved.pop('away_team_')
    resolved = resolved[odds.columns]
    return resolved
