## MODIFIED Requirements

### Requirement: Market names
A market SHALL be named `{kind}_{side}_{period}`, or `{statistic}_{kind}_{side}_{period}` for a market on a statistic
other than the score. The kinds SHALL be `moneyline`, with the sides `home`, `draw` and `away`, `total`, with the
sides `over` and `under`, and `spread`, with the sides `home` and `away`. The periods SHALL be those "Market periods"
lists.

#### Scenario: A soccer moneyline
- **WHEN** a caller parses `moneyline_draw_regulation`
- **THEN** the kind is `moneyline`, the side is `draw` and the period is `regulation`

#### Scenario: A spelled-out period
- **WHEN** a caller parses `total_over_first_half`
- **THEN** the kind is `total`, the side is `over` and the period is `first_half`

#### Scenario: A tennis set
- **WHEN** a caller parses `games_total_over_second_set`
- **THEN** the statistic is `games`, the kind is `total`, the side is `over` and the period is `second_set`

#### Scenario: A period of three words
- **WHEN** a caller parses `spread_home_first_five_innings`
- **THEN** the kind is `spread`, the side is `home` and the period is `first_five_innings`

### Requirement: Regulation and game
The scores of `regulation` SHALL exclude overtime, extra time, extra innings and the shootout, and the scores of `game`
SHALL be `regulation` plus `overtime` plus `shootout`. Where a source supplies `regulation` and no `overtime` or no
`shootout`, the missing period SHALL be taken as zero. The `shootout` score SHALL be one for the side that wins the
shootout and zero for the other.

#### Scenario: Overtime counts in game and not in regulation
- **GIVEN** a game level at 80 to 80 after the fourth quarter and won 90 to 85 by the home team in overtime
- **WHEN** `moneyline_home_game` and `moneyline_draw_regulation` are settled
- **THEN** both are won

#### Scenario: A shootout decides the game
- **GIVEN** a hockey game level at 2 to 2 after regulation and overtime, with the away side winning the shootout
- **WHEN** `moneyline_away_game`, `total_over_game` with a line of 4.5 and `moneyline_draw_regulation` are settled
- **THEN** all three are won, since the game ends 2 to 3

#### Scenario: Extra innings count in game
- **GIVEN** a baseball game level at 3 to 3 after nine innings and won 5 to 3 by the home side in extra innings
- **WHEN** `moneyline_home_game` and `total_under_regulation` with a line of 7.5 are settled
- **THEN** both are won

### Requirement: Derived periods
A period a source does not supply SHALL be derived where its parts are supplied: `first_half` from the first two
quarters, `second_half` from the last two quarters or `regulation` less `first_half`, `first_five_innings` from the
first five innings, `regulation` from the halves, the quarters, the three periods or the nine innings, and `game` as
"Regulation and game" says. A market whose period can be neither read nor derived SHALL raise `ValueError` naming it.

#### Scenario: A first half from quarters
- **GIVEN** a game scored 20, 21, 22 and 31 by the home team over the four quarters
- **WHEN** the market `total_over_first_half` is settled
- **THEN** the home score of `first_half` is 41

#### Scenario: The first five innings
- **GIVEN** a baseball game whose home side scores 1, 0, 2, 0, 1, 3, 0, 0 and 0 over the nine innings
- **WHEN** `total_over_first_five_innings` is settled
- **THEN** the home score of `first_five_innings` is 4 and the home score of `regulation` is 7

#### Scenario: A period nobody can supply
- **GIVEN** soccer scores with only `regulation` and `first_half`
- **WHEN** `total_over_first_quarter` is settled
- **THEN** a `ValueError` is raised whose message names `total_over_first_quarter` and `first_quarter`

## ADDED Requirements

### Requirement: Market periods
The periods SHALL be `regulation`, `game`, `first_half`, `second_half`, `first_quarter` to `fourth_quarter`,
`first_period` to `third_period`, `first_set` to `fifth_set`, `first_inning` to `ninth_inning`, `first_five_innings`,
`overtime` and `shootout`. In baseball `overtime` SHALL be the extra innings.

#### Scenario: Every period parses
- **WHEN** a caller parses `total_over_<period>` for each listed period
- **THEN** the period of each market is the one it names

### Requirement: Sets not played
A set a match did not reach SHALL have no score, and a market on it SHALL have no settled value, the way a match
without a line has none. The sets SHALL NOT be summed into `regulation` or `game`, since a tennis source supplies the
sets won in the match as its `game` score.

#### Scenario: A fourth set in a match won in three
- **GIVEN** a match the home player wins in three sets, its fourth set missing
- **WHEN** `moneyline_home_fourth_set` and `moneyline_home_game` are settled
- **THEN** the set market is missing and the match market is won

#### Scenario: Games in a set
- **GIVEN** a first set won 6 to 4 by the home player and a games line of 9.5
- **WHEN** `games_total_over_first_set` and `moneyline_home_first_set` are settled on the games and the sets
- **THEN** both are won
