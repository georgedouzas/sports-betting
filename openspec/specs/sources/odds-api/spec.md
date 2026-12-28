# sources/odds-api Specification

## Purpose

Defines `OddsApiOddsSource`, the paid odds source that reads time-stamped historical and live bookmaker prices from The Odds API,
pricing each match at the moments the statistics carry, with the key read from an environment variable.

## Requirements

### Requirement: Odds API identity and settings

`OddsApiOddsSource(key_env, markets=None, regions=None)` SHALL be an odds source with the name `odds_api` and the sport `None`.
It MUST keep its arguments as attributes of the same names. `markets` defaults to `['h2h', 'totals', 'spreads']`, and
`regions` defaults to `['eu']`. It MUST NOT take a `moments` argument.

#### Scenario: Settings kept

- **WHEN** a user builds `OddsApiOddsSource(key_env='ODDS_API_KEY', markets=['h2h'], regions=['eu'])`
- **THEN** `key_env`, `markets` and `regions` are `ODDS_API_KEY`, `['h2h']` and `['eu']`

### Requirement: Credential by variable name

`get_data` SHALL append `apiKey=<value>` to each item URL it requests, after `&` when the URL has a query and `?`
otherwise, where the value is read from the environment variable named by `key_env` at the moment of the request. No
item MUST carry the key. A missing variable MUST raise `KeyError` naming it.

#### Scenario: Key added at request time

- **GIVEN** the variable `ODDS_API_KEY` holds `secret`
- **WHEN** a caller gets the data of an item
- **THEN** the URL requested ends in `&apiKey=secret`

#### Scenario: Key never stored

- **WHEN** the source gives the items of a grid naming a season and a kick-off date
- **THEN** no item URL holds the key or `apiKey`

### Requirement: Mapped competitions

The source SHALL map the vendor sports to the leagues of the statistics sources: the English first to fourth
divisions, the Scottish, Dutch, Belgian, Portuguese, Turkish and Greek first divisions, the German, Italian, Spanish
and French first and second divisions, the first divisions of Argentina, Austria, Brazil, China, Denmark, Finland,
Ireland, Japan, Mexico, Norway, Poland, Russia, Sweden, Switzerland and USA, and the basketball leagues `EuroLeague`,
`NBA`, `WNBA`, `NCAAB` and `NBL`.

#### Scenario: NBA mapped

- **WHEN** the grid names `NBA` division 1
- **THEN** the items request the vendor sport `basketball_nba`

#### Scenario: Unmapped season

- **WHEN** the grid names a league and division that map to no vendor sport
- **THEN** the source gives no item for that season

#### Scenario: EuroLeague mapped

- **WHEN** the grid names `EuroLeague` division 1
- **THEN** the items request the vendor sport `basketball_euroleague`

### Requirement: Historical snapshot items

For each season of the grid that maps to a vendor sport, each `date` of the grid and each priced moment, the source
SHALL give one item per distinct snapshot instant: one minute before kick-off for `preplay`, and kick-off plus the
minutes for `inplay`. Its `params` MUST carry the season, the kick-off `date` and the moment, `event_status` and
`event_time` in minutes. Matches sharing a kick-off MUST share the item. Instants before 2020-06-06 or not before now
MUST be skipped.

#### Scenario: Matches kicking off together

- **WHEN** the grid names one kick-off date shared by two matches and two priced moments
- **THEN** the source gives two historical items

### Requirement: Historical request format

A historical item SHALL request `https://api.the-odds-api.com/v4/historical/sports/<sport>/odds` with the query
parameters `regions` and `markets` joined by commas, `oddsFormat=decimal` and `date` as `YYYY-MM-DDTHH:MM:SSZ`.

#### Scenario: In-play item key

- **WHEN** the grid names England division 1 year 2025, the date `2024-08-16 19:00` UTC and `inplay` at 45
- **THEN** one item requests `soccer_epl` at the date `2024-08-16T19:45:00Z` with the `params` of England division 1,
  year 2025, the date `2024-08-16 19:00` UTC, `inplay` and 45

### Requirement: Live item

For each season of the grid that maps to a vendor sport, the source SHALL give one item requesting
`https://api.the-odds-api.com/v4/sports/<sport>/odds` with the same `regions`, `markets` and `oddsFormat` query
parameters and no `date`. Its `params` MUST carry the season alone.

#### Scenario: Live item declared

- **WHEN** the source gives the items of a grid naming England division 1 year 2025
- **THEN** one item requests the live `soccer_epl` odds and its `params` carry no `event_status` and no `date`

### Requirement: Historical snapshot rows

For a historical item, `get_data` SHALL keep only the events whose kick-off plus the moment offset lies within five
minutes of the item's instant. The rows MUST take their status and minutes from the item's `params`, and their league,
division and year from the item rather than from the kick-off.

#### Scenario: Price at the minute

- **WHEN** the in-play 45 item returns two matches priced by `pinnacle` with a home price of 1.8
- **THEN** every row has status `inplay`, event time 45, provider `pinnacle` and `moneyline_home_regulation` 1.8

#### Scenario: Unrequested match left out

- **WHEN** the in-play 45 snapshot of a 19:00 kick-off also prices a match that kicked off at 14:00
- **THEN** only the 19:00 match is returned

#### Scenario: Season from the statistics

- **WHEN** a match kicking off in August 2024 is priced for a grid naming year 2025, as the statistics give it
- **THEN** its item and rows have year 2025, league `England` and division 1

### Requirement: Live snapshot rows

For a live item, `get_data` SHALL take the latest bookmaker `last_update` as the current instant. A match whose
kick-off is before it MUST be `inplay` at the elapsed minutes rounded to the nearest five. Any other match MUST be
`preplay` at minute zero.

#### Scenario: Running match

- **WHEN** a match kicked off at 19:00 and the latest update is at 19:30
- **THEN** its rows are `inplay` at 30 minutes

#### Scenario: Upcoming match

- **WHEN** a match kicks off at 19:00 and the latest update is at 18:30
- **THEN** its rows are `preplay` at 0 minutes

### Requirement: Odds API markets

`get_data` SHALL return one row per event and bookmaker, with the bookmaker key as `provider` and `date` as the
kick-off in UTC. `h2h` SHALL become the `moneyline` of `regulation` for an event whose `sport_key` is soccer and of
`game` for basketball, and `h2h_3_way` the `moneyline` of `regulation`. The outcomes named after the home team, the away
team and `Draw` SHALL be the sides `home`, `away` and `draw`. Unknown keys SHALL be ignored.

#### Scenario: Markets renamed

- **WHEN** a bookmaker prices a `soccer_epl` event with home 1.8, away 4.2, draw 3.5, and over and under 2.5 at 1.9
  and 1.95
- **THEN** the row has `moneyline_home_regulation` 1.8, `moneyline_away_regulation` 4.2, `moneyline_draw_regulation`
  3.5, `total_over_regulation` 1.9, `total_under_regulation` 1.95 and `total_line_regulation` 2.5

### Requirement: Empty odds

`get_data` SHALL return an empty data frame when the items hold no priced event.

#### Scenario: No payloads

- **WHEN** a caller calls `get_data([])`
- **THEN** it returns an empty data frame

### Requirement: Odds API lines

`totals` SHALL become the `total` of the same period as `h2h`, with its outcomes `Over` and `Under` as the sides
`over` and `under` and its `point` as the `total_line`. `spreads` SHALL become the `spread` of that period, with its
outcomes named after the teams as `home` and `away` and the home outcome's `point` as the `spread_line`. A bookmaker that
prices none of the requested markets yields no row.

#### Scenario: A basketball total keeps its own line

- **WHEN** a bookmaker prices a `basketball_nba` event at over 221.5 for 1.91 and the home spread -4.5 for 1.9
- **THEN** the row has `total_over_game` 1.91, `total_line_game` 221.5, `spread_home_game` 1.9 and
  `spread_line_game` -4.5

### Requirement: Odds API period markets

A vendor key with the suffix `_q1` to `_q3` or `_h1` SHALL map like the key without it, to the period
`first_quarter` to `third_quarter` or `first_half`, and a soccer key with the suffix `_h2` to `second_half`. A
basketball key with the suffix `_q4` or `_h2` SHALL be left out, since the vendor does not say whether its prices
count overtime.

#### Scenario: A first-quarter market

- **WHEN** a bookmaker prices `h2h_q1` for a `basketball_nba` event
- **THEN** the prices are in `moneyline_home_first_quarter` and `moneyline_away_first_quarter`

#### Scenario: A fourth quarter whose overtime is unknown

- **WHEN** a bookmaker prices `totals_q4` for a `basketball_nba` event
- **THEN** the row carries no market of the period `fourth_quarter`

### Requirement: Selection required

`required_params` SHALL be `league`, `division`, `year`, `date`, `event_status` and `event_time`, since the vendor
publishes no catalogue of seasons, kick-offs or moments. Without a grid, or with a dictionary missing one of them,
`get_items` and `get_data` MUST raise `ValueError` before any request is made. Its message MUST name the missing keys.

#### Scenario: No grid

- **WHEN** a caller calls `get_items()`
- **THEN** Python raises `ValueError` whose message names `league`, `division`, `year`, `date`, `event_status` and
  `event_time`

#### Scenario: No request without a selection

- **WHEN** a caller calls `get_data()`
- **THEN** Python raises `ValueError` and no URL is requested

#### Scenario: No dates

- **WHEN** the grid names England division 1 year 2025 and the closing moment, and no `date`
- **THEN** Python raises `ValueError` naming `date`

### Requirement: Moments named by the grid

The source SHALL price each combination of the `event_status` and `event_time` values of each dictionary of the grid,
`event_time` in minutes. A moment at `postplay`, or at `preplay` with a minute other than 0, MUST raise `ValueError`
naming the moment.

#### Scenario: Moments from the grid

- **WHEN** the grid is `[{..., 'event_status': ['preplay'], 'event_time': [0]}, {..., 'event_status': ['inplay'],
  'event_time': [45]}]`
- **THEN** the source gives historical items for `preplay` at 0 and `inplay` at 45 only

#### Scenario: A moment that cannot be priced

- **WHEN** the grid names `event_status` `['preplay', 'inplay']` and `event_time` `[0, 45]`
- **THEN** Python raises `ValueError` naming `preplay` at 45

### Requirement: Listed seasons

`get_all_params()` SHALL return, without a request, one dictionary per mapped league and division and per `year` from
the year of `HISTORICAL_START` to the year after the current one, each naming `league`, `division` and `year` alone. A
listed season MAY have no odds, since the vendor publishes no list of what it holds.

#### Scenario: Seasons listed without a request

- **WHEN** a caller calls `get_all_params()` in 2026
- **THEN** it includes `{'league': 'England', 'division': 1, 'year': 2021}` and `{'league': 'NBA', 'division': 1,
  'year': 2027}`
- **AND** no URL is requested
