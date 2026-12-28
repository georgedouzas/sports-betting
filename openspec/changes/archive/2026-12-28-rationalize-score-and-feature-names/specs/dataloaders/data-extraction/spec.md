## MODIFIED Requirements

### Requirement: Known markets are settled
A market of the market model SHALL be settled from the statistics of its match. A post-play target SHALL use the
scores of the market's period, read from the post-play row, or from the in-play row at the period's end for a period
that ends earlier, such as a soccer `first_half` at 45 minutes. An in-play target SHALL use the running `home_score`
and `away_score` at the target moment, and SHALL refuse with `ValueError` a period other than `regulation` or `game`.

#### Scenario: A quarter market in play is refused
- **WHEN** the user extracts `moneyline_home_first_quarter` with `target_event_status='inplay'`
- **THEN** a `ValueError` is raised whose message names `moneyline_home_first_quarter`

#### Scenario: A first half settled from the half-time row
- **GIVEN** soccer statistics of a match 0 to 2 at the 45-minute in-play row and 1 to 3 at the post-play row
- **WHEN** the user extracts `moneyline_away_first_half` with a post-play target
- **THEN** that market is won
