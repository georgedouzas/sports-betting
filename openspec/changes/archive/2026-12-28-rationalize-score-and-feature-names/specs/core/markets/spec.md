## MODIFIED Requirements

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

### Requirement: Complementary groups
`group_markets(markets)` SHALL return the groups of markets that share a kind and a period, each listing its markets
in the order `home`, `draw`, `away`, `over`, `under`. A market alone in its kind and period SHALL form no group, and a
name outside the grammar SHALL be left out.

#### Scenario: Soccer markets
- **WHEN** a caller groups `moneyline_home_regulation`, `moneyline_draw_regulation`, `moneyline_away_regulation`,
  `total_over_regulation`, `total_under_regulation` and `total_over_first_half`
- **THEN** the groups are the three moneyline markets and the two regulation totals
