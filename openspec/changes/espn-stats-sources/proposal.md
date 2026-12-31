# Proposal

## Why

The library reads statistics for soccer and basketball only, so a model of hockey, American football or baseball has
no data to train on. ESPN serves the NHL, the NFL and MLB through the same free scoreboard the NBA source already reads,
with the same events, competitors and line scores, so one reader can serve all four leagues (#197). This change
depends on set-and-innings-periods (#196), which names the innings and the shootout.

## What Changes

- `NHLStatsSource` (`nhl`, sport `ice_hockey`), `NFLStatsSource` (`nfl`, sport `american_football`) and
  `MLBStatsSource` (`mlb`, sport `baseball`) join `NBAStatsSource`, each publishing one league with division 1.
- Each reads the ESPN season list and one scoreboard per month of a season. The NHL names a season by the year it ends
  in, as the NBA does, and the NFL and MLB by the year it starts in, which is how ESPN names them.
- Each keeps the competition games and drops pre-season and exhibition games: all-star games in every league, and the
  4 Nations Face-Off that ESPN files in the NHL regular season.
- The post-play row carries the period scores of each sport: the three periods, the overtime and the shootout of the
  NHL, the four quarters and the overtime of the NFL, and the nine innings and the extra innings of MLB. An inning the
  home side did not need to bat counts zero.
- `MLBStatsSource` carries the hits and the errors of each team as statistics. The NHL and NFL scoreboards carry no
  team count a book prices, so those sources carry the score alone.
- Every row carries the same form features the basketball sources carry, the season and last-three means of
  `score_for`, `score_against` and `wins`.
- The MCP server and `build_dataloader` accept `nhl`, `nfl` and `mlb` as `stats`.
- The NBA source reads ESPN through the shared reader, with no change in what it returns.

## Capabilities

### New Capabilities

- `sources/nhl`: the NHL statistics source, its catalogue, its games, its periods and its snapshots.
- `sources/nfl`: the NFL statistics source, its catalogue, its games, its periods and its snapshots.
- `sources/mlb`: the MLB statistics source, its catalogue, its games, its innings, its counts and its snapshots.

### Modified Capabilities

- `sources/source-contract`: the shipped sources include the three new ones.
- `interfaces/mcp-server`: `build_dataloader` and the tools accept `nhl`, `nfl` and `mlb` as `stats`.

## Impact

- New `src/sportsbet/sources/_common/_espn.py`, the reader the four ESPN sources share, and
  `src/sportsbet/sources/_stats/_nhl.py`, `_nfl.py` and `_mlb.py`. `_stats/_nba.py` keeps only its league settings.
- `src/sportsbet/sources/_common/_basketball.py` becomes `_common/_season.py`, its snapshot builder taking the period
  columns of the sport, and `EuroLeagueStatsSource` imports it from there.
- `sportsbet.sources` re-exports the three sources, and `sportsbet.mcp` lists them in `STATS_SOURCES`.
- New tests `tests/sources/stats/test_nhl.py`, `test_nfl.py` and `test_mlb.py`, on payloads shaped like the recorded
  feed, which exercise the shared reader through each source. No test reaches the network.
- `docs/overview/user_guide/sources.md` gains a section per source.
- No odds source pairs with them yet. `OddsApiOddsSource` maps no hockey, American football or baseball league, and
  that mapping is a follow-up.
