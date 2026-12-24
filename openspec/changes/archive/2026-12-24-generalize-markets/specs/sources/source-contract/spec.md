# Delta for sources/source-contract

## ADDED Requirements

### Requirement: Statistics carry scores, not outcomes

A statistics source MUST carry the running score as `home_score` and `away_score` on its in-play and post-play rows,
and SHALL carry the period scores of "Score columns" on its post-play rows. It MUST NOT carry a column named as a market
of the market model, since the dataloader settles those markets.

#### Scenario: No outcome columns

- **WHEN** the football-data statistics are transformed
- **THEN** no column is named `moneyline_home_regulation`

### Requirement: Score columns

A statistics source SHALL name the score of a period `home_score_<period>` and `away_score_<period>`, with a period
of the market model. It SHALL supply the periods its feed records and no derived period, and it MUST NOT supply a
`game` score where the feed does not say whether overtime was played.

#### Scenario: Quarters, not halves

- **WHEN** a basketball source reads a feed that records the four quarters and the extra periods
- **THEN** its post-play rows carry `home_score_1q` to `home_score_4q` and `home_score_ot`, and no `home_score_1h`

### Requirement: Odds lines

An odds source SHALL quote the line of each line market it prices in a column `total_line_<period>` or
`spread_line_<period>`, on the same row as the prices. A handicap line SHALL be given from the home team's side, so
a home team giving one and a half goals has the line -1.5. A row that prices a line market without its line MUST NOT
occur.

#### Scenario: A totals price carries its line

- **WHEN** a source quotes over 220.5 at 1.91 and under 220.5 at 1.91 for a full basketball game
- **THEN** the row has `total_over_game` 1.91, `total_under_game` 1.91 and `total_line_game` 220.5

### Requirement: Odds format

An odds source SHALL declare the class attribute `odds_format`, one of `decimal`, `american` and `fractional`, with
`decimal` as the default. The prices its `to_snapshots` returns SHALL be converted to decimal before validation, and
its lines SHALL be left unchanged.

#### Scenario: American prices become decimal

- **GIVEN** an odds source with `odds_format = 'american'` whose snapshots price `moneyline_home_game` at -200
- **WHEN** a dataloader reads its snapshots
- **THEN** the price is 1.5

## MODIFIED Requirements

### Requirement: Snapshot output

`to_snapshots(payloads)` SHALL return a long data frame with one row per match and moment, carrying `event_status`,
`event_time`, the kick-off instant `date` in UTC, `league`, `division`, `year`, `home_team` and `away_team`, so that
`date + event_time` is the wall-clock instant of a snapshot. An odds source MUST also carry a `provider` column, one
column per market and the lines of "Odds lines".

#### Scenario: Statistics source builds moments

- **GIVEN** the `MyStats` example source of the `BaseStatsSource` documentation and one played match scored 2 to 1
- **WHEN** a caller calls `to_snapshots` with its payload
- **THEN** the event statuses are `postplay` and `preplay`, the post-play `home_score` is 2 and its `away_score` is 1

### Requirement: Odds schema markets

`BaseOddsSchema.list_odds_cols()` SHALL return every declared column that is neither a snapshot identity column,
`provider`, nor a line column ending in `_line_<period>`. Validation MUST raise `pandera.errors.SchemaError` when a
`postplay` row carries a price in any of these columns, or when a price is not greater than one.

#### Scenario: Price after the match

- **WHEN** a `postplay` row of valid odds snapshots gets the price 1.23 in every market column and the schema
  validates the frame
- **THEN** validation raises `SchemaError`

#### Scenario: A price that is not decimal

- **WHEN** a `preplay` row of valid odds snapshots gets the price 0.8 in a market column and the schema validates the
  frame
- **THEN** validation raises `SchemaError`

#### Scenario: Lines are not prices

- **WHEN** a caller lists the odds columns of a schema declaring `total_over_regulation`, `total_under_regulation` and
  `total_line_regulation`
- **THEN** it returns `['total_over_regulation', 'total_under_regulation']`

## REMOVED Requirements

### Requirement: Market outcomes
**Reason**: Statistics sources supply scores, and the market model settles the markets, since a line market needs the line the odds quote.
**Migration**: Supply `home_score`, `away_score` and the period scores, or call `sportsbet.core.settle_markets`; see "Market names" and "Settled values and unit returns" in `core/markets`.

### Requirement: Market outcome input validation
**Reason**: Statistics sources supply scores, and the market model settles the markets, since a line market needs the line the odds quote.
**Migration**: Supply `home_score`, `away_score` and the period scores, or call `sportsbet.core.settle_markets`; see "Market names" and "Settled values and unit returns" in `core/markets`.
