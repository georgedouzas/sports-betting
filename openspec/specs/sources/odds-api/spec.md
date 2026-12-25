# sources/odds-api Specification

## Purpose

Defines `OddsApi`, the paid odds source that reads time-stamped historical and live bookmaker prices from The Odds API,
pricing each match at the moments the statistics carry, with the key read from an environment variable.

## Requirements

### Requirement: Odds API identity and settings

`OddsApi(key_env, markets=None, regions=None, moments=None)` SHALL be an odds source with the name `odds_api` and the
sport `None`. It MUST keep its arguments as attributes of the same names. `markets` defaults to
`['h2h', 'totals', 'spreads']`, `regions` defaults to `['eu']`, and `moments` holds `(event_status, minutes)` pairs.

#### Scenario: Settings kept

- **WHEN** a user builds `OddsApi(key_env='ODDS_API_KEY', markets=['h2h'], regions=['eu'])`
- **THEN** `key_env`, `markets`, `regions` and `moments` are `ODDS_API_KEY`, `['h2h']`, `['eu']` and `None`

### Requirement: Credential by variable name

`get_data` SHALL append `apiKey=<value>` to each item URL it requests, after `&` when the URL has a query and `?`
otherwise, where the value is read from the environment variable named by `key_env` at the moment of the request. No
item MUST carry the key. A missing variable MUST raise `KeyError` naming it.

#### Scenario: Key added at request time

- **GIVEN** the variable `ODDS_API_KEY` holds `secret`
- **WHEN** a caller gets the data of an item
- **THEN** the URL requested ends in `&apiKey=secret`

#### Scenario: Key never stored

- **WHEN** the source gives the items of a schedule
- **THEN** no item URL holds the key or `apiKey`

### Requirement: Mapped competitions

The source SHALL map the vendor sports to the leagues of the statistics sources: the English first to fourth
divisions, the Scottish, Dutch, Belgian, Portuguese, Turkish and Greek first divisions, the German, Italian, Spanish
and French first and second divisions, the first divisions of Argentina, Austria, Brazil, China, Denmark, Finland,
Ireland, Japan, Mexico, Norway, Poland, Russia, Sweden, Switzerland and USA, and the basketball leagues `Euroleague`,
`NBA`, `WNBA`, `NCAAB` and `NBL`.

#### Scenario: NBA mapped

- **WHEN** the schedule holds a match of `NBA` division 1
- **THEN** the items request the vendor sport `basketball_nba`

### Requirement: Schedule required

`needs_schedule` SHALL be `True`. `get_items` MUST return an empty list when the schedule is `None` or empty, since a
season alone does not say when its matches are played.

#### Scenario: No schedule

- **WHEN** a caller calls `get_items()`
- **THEN** it returns an empty list

### Requirement: Priced moments

When `moments` is `None`, the source SHALL price every distinct pair of `event_status` and `event_time` in minutes that
the schedule carries, except `postplay`. When `moments` is given, it MUST price exactly those pairs.

#### Scenario: Moments from the statistics

- **WHEN** the schedule carries `preplay` at 0, `inplay` at 45 and `postplay` at 0
- **THEN** the source declares historical items for `preplay` at 0 and `inplay` at 45 only

### Requirement: Historical snapshot items

For each league, division and year of the schedule that maps to a vendor sport, and each priced moment, the source
SHALL give one item per distinct snapshot instant: one minute before kick-off for `preplay`, and kick-off plus the
minutes for `inplay`. Its `params` MUST carry the season and the moment, `event_status` and `event_time` in minutes.
Matches sharing an instant MUST share the item. Instants before 2020-06-06 or not before now MUST be skipped.

#### Scenario: Matches kicking off together

- **WHEN** the schedule holds two matches with the same kick-off and two priced moments
- **THEN** the source gives two historical items

### Requirement: Historical request format

A historical item SHALL request `https://api.the-odds-api.com/v4/historical/sports/<sport>/odds` with the query
parameters `regions` and `markets` joined by commas, `oddsFormat=decimal` and `date` as `YYYY-MM-DDTHH:MM:SSZ`.

#### Scenario: In-play item key

- **WHEN** an England 2025 match kicks off at `2024-08-16 19:00` UTC and `inplay` at 45 is priced
- **THEN** one item requests `soccer_epl` at the date `2024-08-16T19:45:00Z` with the `params` of England division 1,
  year 2025, `inplay` and 45

### Requirement: Live item

For each league, division and year of the schedule that maps to a vendor sport, the source SHALL give one item
requesting `https://api.the-odds-api.com/v4/sports/<sport>/odds` with the same `regions`, `markets` and `oddsFormat`
query parameters and no `date`. Its `params` MUST carry the season alone.

#### Scenario: Live item declared

- **WHEN** the source gives the items of an England 2025 schedule
- **THEN** one item requests the live `soccer_epl` odds and its `params` carry no `event_status`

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

- **WHEN** a match kicking off in August 2024 belongs to the 2025 schedule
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

A vendor key with the suffix `_q1` to `_q3` or `_h1` SHALL map like the key without it, to the period `1q` to `3q` or
`1h`, and a soccer key with the suffix `_h2` to `2h`. A basketball key with the suffix `_q4` or `_h2` SHALL be left out,
since the vendor does not say whether its prices count overtime.

#### Scenario: A first-quarter market

- **WHEN** a bookmaker prices `h2h_q1` for a `basketball_nba` event
- **THEN** the prices are in `moneyline_home_1q` and `moneyline_away_1q`

#### Scenario: A fourth quarter whose overtime is unknown

- **WHEN** a bookmaker prices `totals_q4` for a `basketball_nba` event
- **THEN** the row carries no market of the period `4q`
