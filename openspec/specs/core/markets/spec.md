# core/markets Specification

## Purpose

A market is a bet a bookmaker prices on a match: the moneyline, the total or the spread, settled over one period of the
match. The market model names markets the way bookmakers do for every sport, says which period a market settles on,
settles it from the period scores and the line the odds quote, and converts the odds formats the feeds use into
decimal.

## Requirements

### Requirement: Market names
A market SHALL be named `{kind}_{side}_{period}`. The kinds SHALL be `moneyline`, with the sides `home`, `draw` and
`away`, `total`, with the sides `over` and `under`, and `spread`, with the sides `home` and `away`. The periods SHALL
be `regulation`, `game`, `first_half`, `second_half`, `first_quarter` to `fourth_quarter`, `first_period` to
`third_period` and `overtime`.

#### Scenario: A soccer moneyline
- **WHEN** a caller parses `moneyline_draw_regulation`
- **THEN** the kind is `moneyline`, the side is `draw` and the period is `regulation`

#### Scenario: A spelled-out period
- **WHEN** a caller parses `total_over_first_half`
- **THEN** the kind is `total`, the side is `over` and the period is `first_half`

### Requirement: Parsing market names
`parse_market(name)` SHALL return the kind, the side and the period of a market, and SHALL raise `ValueError` naming
the token that is outside the vocabulary. `is_market(name)` SHALL return whether a name follows the grammar.

#### Scenario: A side the kind does not have
- **WHEN** a caller parses `total_home_game`
- **THEN** a `ValueError` is raised whose message names `home`

#### Scenario: A name outside the grammar
- **WHEN** a caller asks `is_market('both_teams_to_score')`
- **THEN** it returns `False`

### Requirement: Regulation and game
The scores of `regulation` SHALL exclude overtime and extra time, and the scores of `game` SHALL include them. Where a
source supplies `regulation` and no `overtime`, `overtime` SHALL be taken as zero.

#### Scenario: Overtime counts in game and not in regulation
- **GIVEN** a game level at 80 to 80 after the fourth quarter and won 90 to 85 by the home team in overtime
- **WHEN** `moneyline_home_game` and `moneyline_draw_regulation` are settled
- **THEN** both are won

### Requirement: Derived periods
A period a source does not supply SHALL be derived where its parts are supplied: `first_half` from the first two
quarters, `second_half` from the last two quarters or from `regulation` less `first_half`, `regulation` from the two
halves, the four quarters or the three periods, and `game` from `regulation` and `overtime`. A market whose period can
be neither read nor derived SHALL raise `ValueError` naming the market and the period.

#### Scenario: A first half from quarters
- **GIVEN** a game scored 20, 21, 22 and 31 by the home team over the four quarters
- **WHEN** the market `total_over_first_half` is settled
- **THEN** the home score of `first_half` is 41

#### Scenario: A period nobody can supply
- **GIVEN** soccer scores with only `regulation` and `first_half`
- **WHEN** `total_over_first_quarter` is settled
- **THEN** a `ValueError` is raised whose message names `total_over_first_quarter` and `first_quarter`

### Requirement: Moneyline settlement
A moneyline market SHALL settle on the scores of its period: `home` is won when the home score is higher, `away` when
the away score is higher, and `draw` when they are level. Otherwise it is lost. A moneyline market SHALL never be void.

#### Scenario: Three-way settlement
- **WHEN** the regulation scores are 2 to 1, 1 to 1 and 0 to 3
- **THEN** `moneyline_home_regulation` settles `[1, 0, 0]`, `moneyline_draw_regulation` `[0, 1, 0]` and
  `moneyline_away_regulation` `[0, 0, 1]`

### Requirement: Total settlement
A `total` market SHALL compare the sum of the two scores of its period with the line of its match: `over` is won above
the line and lost below it, and `under` the reverse.

#### Scenario: A basketball total with its own line
- **WHEN** a game ends 112 to 109 and its line is 220.5
- **THEN** `total_over_game` is won and `total_under_game` is lost

### Requirement: Spread settlement
A `spread` market SHALL add the line of its match, given from the home side, to the home score of its period and
compare the result with the away score: `home` is won when the result is higher and lost when it is lower, and `away`
the reverse.

#### Scenario: The favourite covers
- **WHEN** a game ends 110 to 104 and the home line is -4.5
- **THEN** `spread_home_game` is won and `spread_away_game` is lost

### Requirement: Void and quarter lines
A line market whose result is level with its line SHALL be void. A line ending in `.25` or `.75` SHALL settle as two
half stakes, at the half line and the whole line on either side of it. A match without a line SHALL have no settled
value.

#### Scenario: A push on a whole line
- **WHEN** a match ends 2 to 1 and the `total` line is 3
- **THEN** both `total_over_regulation` and `total_under_regulation` are void

#### Scenario: A quarter spread
- **WHEN** a match ends 1 to 1 and the home spread line is -0.25
- **THEN** `spread_home_regulation` is half lost and `spread_away_regulation` is half won

### Requirement: Settled values
`settle_markets(scores, lines, markets)` SHALL return one column per market whose values are the settled share of a
bet: 0 lost, 0.25 half lost, 0.5 void, 0.75 half won and 1 won. A row without a settled value SHALL be missing.

#### Scenario: Every settlement has a value
- **WHEN** markets settle lost, half lost, void, half won and won
- **THEN** their values are 0, 0.25, 0.5, 0.75 and 1

### Requirement: Unit returns
A bet's won share SHALL be `max(2 * value - 1, 0)`, its lost share `max(1 - 2 * value, 0)`, and its void share the
rest. `compute_unit_returns(values, odds)` SHALL return the won share times the odds minus one, minus the lost share,
so for the values 0 and 1 it is the value times the odds minus one.

#### Scenario: Unit returns of every settlement
- **WHEN** a bet at decimal odds 2.0 settles 1, 0.75, 0.5, 0.25 and 0
- **THEN** the unit returns are 1.0, 0.5, 0.0, -0.5 and -1.0

### Requirement: Complementary groups
`group_markets(markets)` SHALL return the groups of markets that share a kind and a period, each listing its markets
in the order `home`, `draw`, `away`, `over`, `under`. A market alone in its kind and period SHALL form no group, and a
name outside the grammar SHALL be left out.

#### Scenario: Soccer markets
- **WHEN** a caller groups `moneyline_home_regulation`, `moneyline_draw_regulation`, `moneyline_away_regulation`,
  `total_over_regulation`, `total_under_regulation` and `total_over_first_half`
- **THEN** the groups are the three moneyline markets and the two regulation totals

### Requirement: Odds formats
`convert_odds(prices, odds_format)` SHALL return decimal odds. `decimal` SHALL be returned unchanged. `american` SHALL
map a positive price `a` to `1 + a / 100` and a negative price `a` to `1 + 100 / -a`. `fractional` SHALL map a price
`f` to `1 + f`. Any other format SHALL raise `ValueError` naming the formats it accepts.

#### Scenario: American prices
- **WHEN** a caller converts `[150, -200]` from `american`
- **THEN** it returns `[2.5, 1.5]`

#### Scenario: Fractional prices
- **WHEN** a caller converts `[2.5]` from `fractional`
- **THEN** it returns `[3.5]`

### Requirement: Implied probabilities

`compute_implied_probabilities(prices)` SHALL return a frame of the columns and index of `prices`, decimal prices
named by market. For each group of `group_markets`, a probability SHALL be `1 / price` divided by the sum of the
group's `1 / price`, so the margin is removed proportionally and the group sums to 1. A group missing a price SHALL be
missing in every column. A market in no group SHALL be `1 / price`.

#### Scenario: A three-way market sums to one

- **GIVEN** prices 2.0, 3.5 and 4.0 for `moneyline_home_regulation`, `moneyline_draw_regulation` and
  `moneyline_away_regulation`
- **WHEN** a caller computes the implied probabilities
- **THEN** they are 0.5, 0.2857 and 0.25 divided by 1.0357, and they sum to 1

#### Scenario: A missing price leaves its group missing

- **GIVEN** a match whose `total_under_regulation` price is missing
- **WHEN** a caller computes the implied probabilities
- **THEN** its `total_over_regulation` and `total_under_regulation` probabilities are missing
