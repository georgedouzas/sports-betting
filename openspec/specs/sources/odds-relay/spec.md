# sources/odds-relay Specification

## Purpose

Defines `OddsRelayOddsSource`, the paid odds source that reads the closing and the current prices of soccer matches from
OddsRelay, with the lay prices of the betting exchanges as providers of their own.

## Requirements

### Requirement: OddsRelay identity and settings

`OddsRelayOddsSource(key_env, markets=None, bookmakers=None, region='uk')` SHALL be an odds source with the name
`odds_relay`, the sport `soccer` and the default odds type `unibet`. It MUST keep its arguments as attributes of the
same names. `markets` defaults to `['h2h', 'over_under']`, and `bookmakers` to `unibet` and the exchanges
`betfair_exchange`, `smarkets` and `matchbook`. Another market, an empty list, or a region other than `uk` without
`bookmakers` MUST raise `ValueError` before any request.

#### Scenario: Another region without bookmakers

- **WHEN** a caller gets the items of `OddsRelayOddsSource(key_env='ODDSRELAY_KEY', region='us')`
- **THEN** Python raises `ValueError` asking for the `bookmakers` of `us`

### Requirement: Key sent in a header

`get_data` SHALL send `Authorization: Bearer <value>` with each request, the value read from the environment variable
named by `key_env` at the moment of the request. No item MUST carry the key. A missing variable MUST raise `KeyError`
naming it.

#### Scenario: Key added at request time

- **GIVEN** the variable `ODDSRELAY_KEY` holds `secret`
- **WHEN** a caller gets the data of an item
- **THEN** the request carries `Authorization: Bearer secret` and the item's URL does not hold `secret`

### Requirement: Closing price items

For each season of the grid that maps to vendor leagues, the source SHALL give one item per UTC day of its kick-offs,
whose `params` carry the season alone. A day before the archive starts, 2026-10-17 in `uk` and 2026-11-16 elsewhere, or
less than 30 hours after its start, when its closing prices are not published yet, MUST have no item.

#### Scenario: Matches of one day

- **WHEN** the grid names two kick-offs of 2026-12-26 for England division 1 year 2027
- **THEN** the source gives one item, which requests the closing prices of `2026-12-26`

#### Scenario: A day before the archive

- **WHEN** the grid names a kick-off on 2026-10-16
- **THEN** the source gives no item for it

### Requirement: Live price item

A season of the grid with a kick-off still to come SHALL have one item requesting the live board of its leagues. A
season whose matches have all kicked off MUST have none.

#### Scenario: Played matches buy no live prices

- **WHEN** every kick-off of the grid is in the past
- **THEN** no item requests the live board

### Requirement: Priced moments

The source SHALL price `preplay` at 0 alone. An `inplay` moment SHALL have no item. A `postplay` moment, or `preplay` at
another minute, MUST raise `ValueError` naming the moment.

#### Scenario: Statistics with an in-play moment

- **WHEN** the grid names `preplay` at 0 and `inplay` at 45
- **THEN** the source gives the items of the closing prices alone

### Requirement: Pages read in turn

`get_data` SHALL send one request at a time, and SHALL follow the cursor of an answer until its last page.

#### Scenario: An answer of two pages

- **WHEN** the first answer carries a cursor and the second does not
- **THEN** the snapshots hold the matches of both

### Requirement: OddsRelay markets

`get_data` SHALL return one row per match and provider at `preplay` 0, with `date` as the kick-off in UTC. `h2h` SHALL
become the `moneyline` of `regulation` and `over_under` its `total` at 2.5 goals. The lay prices of an exchange SHALL be
rows of the provider `<exchange>_lay`. An outcome SHALL take the side of the team its name is closest to, and a market
whose names fit neither team MUST be left out. A match listed twice under the same names SHALL keep one row per
provider.

#### Scenario: Back and lay prices apart

- **WHEN** `betfair_exchange` prices the home side at 1.8 to back and 1.82 to lay
- **THEN** the rows of `betfair_exchange` and `betfair_exchange_lay` have `moneyline_home_regulation` 1.8 and 1.82

#### Scenario: A bookmaker's own names

- **WHEN** a bookmaker prices `Man Utd`, `Draw` and `Man City` for Manchester City against Manchester United
- **THEN** the price of `Man City` is `moneyline_home_regulation`

### Requirement: Seasons of the archive

`required_params` SHALL be `league`, `division`, `year`, `date`, `event_status` and `event_time`. `get_all_params()`
SHALL return, without a request, one dictionary per mapped league and division and per `year` from 2027 to the year
after the current one.

#### Scenario: Seasons listed without a request

- **WHEN** a caller calls `get_all_params()` in 2026
- **THEN** it includes `{'league': 'England', 'division': 1, 'year': 2027}` and no URL is requested

### Requirement: Competitions of a league

The source SHALL leave out of the closing prices a match whose competition is not one of the vendor leagues its season
maps to, since the vendor answers a league name with every competition whose name starts with it.

#### Scenario: Under-21 matches

- **WHEN** the closing prices of England division 1 hold a match of `soccer_premier_league_2_division_2`
- **THEN** the snapshots do not hold that match

### Requirement: Corners total

When `markets` names `corners_over_under`, the source SHALL give the full match total of corners as
`corners_total_over_regulation` and `corners_total_under_regulation`, at the provider's line whose two prices are
closest, in `corners_total_line_regulation`. The lay prices of an exchange SHALL take their own line. A line without
both prices MUST NOT be quoted, and the corners of a half MUST be left out. The default `markets` MUST NOT include the
corners.

#### Scenario: Main line

- **WHEN** `unibet` prices 9.5 corners at 1.7 and 2.1, and 10.5 corners at 2.0 and 1.8
- **THEN** its row has `corners_total_line_regulation` 10.5, `corners_total_over_regulation` 2.0 and
  `corners_total_under_regulation` 1.8

#### Scenario: Default markets

- **WHEN** a caller gets the items of `OddsRelayOddsSource(key_env='ODDSRELAY_KEY')`
- **THEN** no item requests `corners_over_under`
