# Delta for sources/odds-api

## ADDED Requirements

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

## MODIFIED Requirements

### Requirement: Odds API markets

`to_snapshots` SHALL return one row per event and bookmaker, with the bookmaker key as `provider` and `date` as the
kick-off in UTC. `h2h` SHALL become the `moneyline` of `regulation` for an event whose `sport_key` is soccer and of
`game` for basketball, and `h2h_3_way` the `moneyline` of `regulation`. The outcomes named after the home team, the away
team and `Draw` SHALL be the sides `home`, `away` and `draw`. Unknown keys SHALL be ignored.

#### Scenario: Markets renamed

- **WHEN** a bookmaker prices a `soccer_epl` event with home 1.8, away 4.2, draw 3.5, and over and under 2.5 at 1.9
  and 1.95
- **THEN** the row has `moneyline_home_regulation` 1.8, `moneyline_away_regulation` 4.2, `moneyline_draw_regulation`
  3.5, `total_over_regulation` 1.9, `total_under_regulation` 1.95 and `total_line_regulation` 2.5

### Requirement: Historical snapshot rows

For a historical payload, `to_snapshots` SHALL keep only the events whose kick-off plus the moment offset lies within
five minutes of the item's instant. The rows MUST take their status and minutes from the item, and their league,
division and year from the item rather than from the kick-off.

#### Scenario: Price at the minute

- **WHEN** the in-play 45 item returns two matches priced by `pinnacle` with a home price of 1.8
- **THEN** every row has status `inplay`, event time 45, provider `pinnacle` and `moneyline_home_regulation` 1.8

#### Scenario: Unrequested match left out

- **WHEN** the in-play 45 snapshot of a 19:00 kick-off also prices a match that kicked off at 14:00
- **THEN** only the 19:00 match is returned

#### Scenario: Season from the statistics

- **WHEN** a match kicking off in August 2024 belongs to the 2025 schedule
- **THEN** its rows have year 2025, league `England` and division 1
