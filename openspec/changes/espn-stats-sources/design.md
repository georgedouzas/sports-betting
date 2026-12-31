# Design

## Context

`NBAStatsSource` in `src/sportsbet/sources/_stats/_nba.py` reads the ESPN season list, one scoreboard per month, keeps
the competition games, and reads each side's line scores into quarters and an overtime and its `statistics` into
counts. `_common/_basketball.py` builds the snapshots from a season of games, with the form features computed from
`home_points` and `away_points`, and `EuroLeagueStatsSource` shares it. Recorded payloads from December 2026 show the
NHL, NFL and MLB scoreboards have the NBA's shape: the same `events`, `competitions`, `competitors`, `linescores`,
`status.type.completed` and `season.type`, and the same season list. They differ in four ways:

- The NHL lists a shootout as a fifth line score, one for the winner and zero for the loser, and marks the game
  `Final/SO`. A play-off game can run several overtimes, each a line score of its own.
- The NFL names a season by the year it starts in, so the Super Bowl of February 2025 is the 2024 season. MLB names it
  by the year it is played in. The NHL names it by the year it ends in, as the NBA does.
- MLB gives the home side eight line scores when it did not bat in the ninth, and a called game fewer than nine.
- The NHL files the 4 Nations Face-Off, national teams under the competition type `QRR`, in its regular season. Every
  league files an all-star game under `ALLSTAR`.

## Goals / Non-Goals

**Goals:**

- One ESPN reader for the four leagues, configured per league, with each source a thin class of its own.
- The NBA source returns exactly what it returns today.

**Non-Goals:**

- Odds for these leagues. `OddsApiOddsSource` maps none of them, and adding the mapping is a separate change.
- In-play rows. The scoreboard is read after the games, as the NBA's is.
- Hockey shots, American football yards or any count the scoreboard does not carry at team level. The NHL scoreboard's
  `statistics` are leaders' figures, and the NFL's are empty.

## Decisions

### A league is a settings record, and the reader is functions

`_common/_espn.py` holds a private `_EspnLeague` named tuple, the sport and league path segments, the league name,
the months of a season as `(year offset, month)` pairs, the competition types to drop, the period reader and the count
names, and the functions that read the season list, build the month items and read a month's games. Each source sets
one `_EspnLeague` and calls those functions from `_get_items` and `_get_data`. A shared `BaseEspnStatsSource` was
considered and dropped, since the four classes would differ in data only, and a base class must be public under the
constitution with nothing for a client to subclass.

### The period reader is per sport

Each league supplies a function from a side's line scores and the status detail to its period columns. Basketball and
American football read four quarters and sum the rest into `overtime`. Hockey reads three periods, takes the last line
score as `shootout` when the detail ends in `SO`, and sums the periods between into `overtime`. Baseball reads nine
innings, fills an inning the other side batted with zero, and sums the rest into `overtime`. The periods are the
market model's, from set-and-innings-periods.

### The snapshot builder becomes sport-agnostic

`_common/_basketball.py` moves to `_common/_season.py`, and `_build_snapshots` takes the period score columns of the
sport rather than reading the basketball list, so every column ordering stays as it is for the basketball sources.
The form features read `home_points` and `away_points`, which every sport has, so they need no change.

### Exhibitions are dropped by competition type

The NBA drops `ALLSTAR`, the NHL `ALLSTAR` and `QRR`, the NFL and MLB `ALLSTAR`, and every league drops season type
1. Keeping only `STD` was considered, but the recorded payloads hold only regular season and some play-off months, and
a play-off series could carry a type the recordings lack, so dropping the known exhibitions is the safer rule.

### Names follow the NBA source

`NHLStatsSource`, `NFLStatsSource` and `MLBStatsSource` take the league as the vendor part, as `NBAStatsSource` does,
with the names `nhl`, `nfl` and `mlb`. The sports are `ice_hockey`, `american_football` and `baseball`, snake case
like `soccer` and `basketball`.

## Risks / Trade-offs

- [ESPN changes or withdraws its unofficial API] → The NBA source carries the same risk today, and the tests run on
  recorded shapes, so a change shows as empty data rather than a failing gate.
- [A season list includes future seasons, such as 2027] → A month with no events gives no rows, as for the NBA.
- [A called MLB game leaves `regulation` missing, so its `game` markets have no settled value] → It is rare, and a
  missing settlement is what a match without a line already gives.
- [A new exhibition type appears] → It shows up as unknown teams. The test of each source names the types it drops.
