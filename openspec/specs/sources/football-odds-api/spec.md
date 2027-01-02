# sources/football-odds-api Specification

## Purpose

Defines `FootballOddsApiOddsSource`, the keyed soccer odds source that reads the closing, the opening and the latest
pre-match prices of each bookmaker from FootballOddsAPI, with the key read from an environment variable.

## Requirements

### Requirement: FootballOddsAPI identity and settings

`FootballOddsApiOddsSource(key_env, bookmakers=None, markets=None, opening=False, request_interval=0.1)` SHALL be an odds
source with the name `football_odds_api`, the sport `soccer` and the default odds type `betby`. It MUST keep its
arguments as attributes of the same names. `bookmakers` defaults to `['betby']`, and `markets` to `['1x2', 'ah', 'ou']`.

#### Scenario: Identity

- **WHEN** a user reads `name`, `sport` and `default_odds_type` of `FootballOddsApiOddsSource`
- **THEN** they are `football_odds_api`, `soccer` and `betby`

### Requirement: Key in a header

Every request SHALL carry the header `X-Api-Key` with the value of the environment variable named by `key_env`, read at
the moment of the request, and SHALL start at least `request_interval` seconds after the one before it. A `Retry-After`
of up to an hour SHALL be waited. No item MUST carry the key. A missing variable MUST raise `KeyError` naming it.

#### Scenario: Key never stored

- **GIVEN** the variable `FOOTBALL_ODDS_API_KEY` holds `secret-key`
- **WHEN** a caller gets the items of England division 1 and their data
- **THEN** each request carries `X-Api-Key: secret-key`, and no item URL holds `secret-key`

### Requirement: Season items

The source SHALL map the vendor leagues to the leagues of the football-data statistics, and ask `/fixtures` for the
leagues the grid names only. It SHALL give one item per league and season with a listed match, whose `params` carry
`league`, `division` and `year`. The year MUST be the one the season ends in: the vendor's `season` of the match plus
one, or `season` itself in Argentina, Brazil, China, Finland, Ireland, Norway, Sweden and USA, whose seasons are
calendar years.

#### Scenario: Two seasons listed

- **WHEN** the vendor lists England division 1 matches of the seasons 2026 and 2027
- **THEN** the items are of the years 2027 and 2028

#### Scenario: Calendar year season

- **WHEN** the vendor lists Sweden division 1 matches of the season 2026
- **THEN** the one item is of the year 2026

#### Scenario: A match after the summer

- **WHEN** the vendor lists an England division 1 match in July 2027 under the season 2026
- **THEN** its item is of the year 2027

### Requirement: Priced matches

`get_data` SHALL ask `/history` once for each match of the item's season and each of the `bookmakers` that the vendor
lists for the match. With the key `demo`, it MUST leave out the matches that kicked off more than 6 days ago, which that
key cannot read.

#### Scenario: Bookmaker without the match

- **GIVEN** the bookmakers `bet365` and `kambi`
- **WHEN** the vendor lists a match with the feeds `kambi` and `betsson`
- **THEN** one request is made, for `kambi`

### Requirement: Closing, latest and opening prices

`get_data` SHALL return one row per match and provider at `preplay` 0. The prices of each market SHALL be its last ones
for a match that has started, and the ones on offer now for an upcoming match, which has none while the market is
closed. With `opening=True` they SHALL be the first ones of the market.

#### Scenario: Market closed before the kick-off

- **WHEN** the last snapshot of a played match holds no odds
- **THEN** the row has the odds of the snapshot before it

#### Scenario: Market closed now

- **WHEN** the last snapshot of every market of an upcoming match holds no odds
- **THEN** the match has no row

### Requirement: FootballOddsAPI markets

The vendor's `1x2`, `ah` and `ou` SHALL become the `moneyline`, the `spread` and the `total` of `regulation`. A spread
and a total SHALL be quoted at the line whose two prices are closest, in `spread_line_regulation`, given from the home
side, and `total_line_regulation`. A line without both prices MUST NOT be quoted, and neither a market outside
`markets`.

#### Scenario: Main line

- **WHEN** a bookmaker prices over and under 2.5 at 1.75 and 2.1, and 2.75 at 1.95 and 1.9
- **THEN** the row has `total_line_regulation` 2.75, `total_over_regulation` 1.95 and `total_under_regulation` 1.9
