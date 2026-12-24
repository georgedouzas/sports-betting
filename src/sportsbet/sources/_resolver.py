"""Pair the odds of one feed to the matches of another when the two name their clubs differently."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import re
import unicodedata

import pandas as pd

from ..core import ALIASES, GROUPS_COLS, MATCH_COLS, TEAMS_COLS

NOISE = {'fc', 'afc', 'cf', 'sc', 'ac', 'as', 'ss', 'us', 'if', 'bk', 'club', 'the'}
MIN_PREFIX = 3
MIN_SIMILARITY = 0.6
MIN_MARGIN = 0.15
KICKOFF_TOLERANCE = pd.Timedelta('36h')


def _map_odds_names(stats: pd.DataFrame, odds: pd.DataFrame, aliases: dict[str, str]) -> dict:
    """Return, per league and season, the odds names mapped to the statistics names."""
    given = {normalize_team_name(name): normalize_team_name(alias) for name, alias in aliases.items()}
    mapping: dict = {}
    for key, odds_group in odds.groupby(GROUPS_COLS):
        stats_group = stats[(stats[GROUPS_COLS] == pd.Series(key, index=GROUPS_COLS)).all(axis=1)]
        if stats_group.empty:
            continue
        stats_names = set(build_roster(stats_group))
        odds_names = {given.get(name, name) for name in build_roster(odds_group)}
        paired, _, _ = pair_rosters(stats_names, odds_names)
        mapping[key] = {**given, **paired}
    return mapping


def normalize_team_name(name: str) -> str:
    """Return a team name with the parts that carry no meaning removed.

    Args:
        name:
            The team name to normalize.

    Returns:
        The normalized name: lower case, without accents, punctuation or noise words.

    Examples:
        >>> from sportsbet.sources import normalize_team_name
        >>> normalize_team_name('Atlético Madrid CF')
        'atletico madrid'
    """
    text = unicodedata.normalize('NFKD', str(name))
    text = ''.join(character for character in text if not unicodedata.combining(character))
    text = re.sub(r'[^a-z0-9 ]', '', text.lower())
    tokens = [token for token in text.split() if token not in NOISE]
    return ' '.join(tokens)


def count_common_prefix(one: str, other: str) -> int:
    """Return how many characters two strings begin with in common.

    Args:
        one:
            The first string.

        other:
            The second string.

    Returns:
        The number of leading characters the two share.

    Examples:
        >>> from sportsbet.sources import count_common_prefix
        >>> count_common_prefix('manchester united', 'manchester city')
        11
    """
    common = 0
    for character, candidate in zip(one, other, strict=False):
        if character != candidate:
            break
        common += 1
    return common


def measure_names_similarity(one: str, other: str) -> float:
    """Return how alike two names are, by the tokens they begin with in common.

    Args:
        one:
            The first name.

        other:
            The second name.

    Returns:
        A score in `[0.0, 1.0]`, higher the more the names share.

    Examples:
        >>> from sportsbet.sources import measure_names_similarity
        >>> measure_names_similarity('manchester united', 'man united')
        1.0
    """
    tokens, others = sorted([one.split(), other.split()], key=len)
    if not tokens or not others:
        return 0.0
    total = 0.0
    for token in tokens:
        scores = [
            count_common_prefix(token, candidate) / min(len(token), len(candidate))
            for candidate in others
            if count_common_prefix(token, candidate) >= MIN_PREFIX
        ]
        total += max(scores, default=0.0)
    return total / len(tokens)


def pair_rosters(
    normalized_stats_names: set[str],
    normalized_odds_names: set[str],
) -> tuple[dict[str, str], set[str], set[str]]:
    """Return the odds names paired to the stats names, and the names left unpaired on each side.

    Args:
        normalized_stats_names:
            The normalized club names of the statistics source.

        normalized_odds_names:
            The normalized club names of the odds source.

    Returns:
        The odds-to-stats name pairing, the odds names left unpaired, and the stats names left unpaired.

    Examples:
        >>> from sportsbet.sources import pair_rosters
        >>> pair_rosters({'manchester united', 'arsenal'}, {'man united', 'chelsea'})
        ({'man united': 'manchester united'}, {'chelsea'}, {'arsenal'})
    """
    matched = {name: name for name in normalized_odds_names & normalized_stats_names}
    unpaired_odds = normalized_odds_names - set(matched)
    unpaired_stats = normalized_stats_names - set(matched.values())
    candidates = []
    for name in unpaired_odds:
        scores = sorted(((measure_names_similarity(name, other), other) for other in unpaired_stats), reverse=True)
        if not scores:
            break
        best, runner_up = scores[0], (scores[1] if len(scores) > 1 else (0.0, ''))
        candidates.append((best[0], best[0] - runner_up[0], name, best[1]))
    for score, margin, name, other in sorted(candidates, reverse=True):
        if name not in unpaired_odds or other not in unpaired_stats:
            continue
        alone = len(unpaired_odds) == 1 and len(unpaired_stats) == 1
        if score >= MIN_SIMILARITY and (margin >= MIN_MARGIN or alone):
            matched[name] = other
            unpaired_odds.discard(name)
            unpaired_stats.discard(other)
    return matched, unpaired_odds, unpaired_stats


def build_roster(data: pd.DataFrame) -> dict[str, str]:
    """Return the clubs of a frame, keyed by their normalized name and valued by how they are written.

    Args:
        data:
            The snapshots whose team columns hold the clubs.

    Returns:
        The clubs, keyed by normalized name and valued by their original spelling.

    Examples:
        >>> import pandas as pd
        >>> from sportsbet.sources import build_roster
        >>> data = pd.DataFrame({'home_team': ['Manchester United'], 'away_team': ['Arsenal FC']})
        >>> build_roster(data)
        {'manchester united': 'Manchester United', 'arsenal': 'Arsenal FC'}
    """
    return {normalize_team_name(name): name for col in TEAMS_COLS for name in data[col]}


def normalize_identity(data: pd.DataFrame, mapping: dict | None = None) -> pd.DataFrame:
    """Return the match columns with the team names normalized, and remapped when a mapping is given.

    Args:
        data:
            The snapshots whose match columns are read.

        mapping:
            The per-league, per-season odds-to-stats name mapping. `None` only normalizes.

    Returns:
        The match columns with normalized, and optionally remapped, team names.

    Examples:
        >>> import pandas as pd
        >>> from sportsbet.sources import normalize_identity
        >>> data = pd.DataFrame(
        ...     {
        ...         'league': ['England'],
        ...         'division': [1],
        ...         'year': [2025],
        ...         'home_team': ['Manchester United'],
        ...         'away_team': ['Arsenal FC'],
        ...     }
        ... )
        >>> normalize_identity(data)[['home_team', 'away_team']].to_dict('records')
        [{'home_team': 'manchester united', 'away_team': 'arsenal'}]
    """
    identity = data[MATCH_COLS].copy()
    for col in TEAMS_COLS:
        identity[col] = identity[col].map(normalize_team_name)
    if mapping is None:
        return identity
    keys = list(zip(*[data[col] for col in GROUPS_COLS], strict=True))
    for col in TEAMS_COLS:
        identity[col] = [mapping.get(key, {}).get(name, name) for key, name in zip(keys, identity[col], strict=True)]
    return identity


def _to_kickoff(dates: pd.Series) -> pd.Series:
    """Return the kick-offs as UTC instants of one resolution, so the two sources can be joined on them."""
    return pd.to_datetime(dates, utc=True).astype('datetime64[ns, UTC]')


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
    canonical = normalize_identity(matches).assign(
        kickoff=_to_kickoff(matches['date']).to_numpy(),
        date_=matches['date'].to_numpy(),
        home_team_=matches['home_team'].to_numpy(),
        away_team_=matches['away_team'].to_numpy(),
    )
    resolved = odds.assign(
        **{col: normalize_identity(odds, mapping)[col] for col in MATCH_COLS},
        kickoff=_to_kickoff(odds['date']),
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
    resolved = resolved[found.to_numpy()].sort_values('order_').reset_index(drop=True)
    resolved['date'] = resolved.pop('date_')
    resolved['home_team'] = resolved.pop('home_team_')
    resolved['away_team'] = resolved.pop('away_team_')
    resolved = resolved[odds.columns]
    return resolved
