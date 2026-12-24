# Delta for sources/sample

## MODIFIED Requirements

### Requirement: Sample statistics snapshots

`SampleSoccerStats.to_snapshots` SHALL return, for each of the 380 matches of a league, a `preplay` row at time zero
with `home_points_avg` and `away_points_avg`, an `inplay` row at 45 minutes with the half-time score, and a `postplay`
row at time zero with the full-time score. The in-play and post-play rows MUST carry `home_score` and `away_score`, and
the post-play row `home_score_regulation`, `away_score_regulation`, `home_score_1h` and `away_score_1h`.

#### Scenario: Three moments

- **WHEN** a user reads the England 2024 statistics through `fetch_payloads` and `to_snapshots`
- **THEN** the event statuses are `inplay`, `postplay` and `preplay`

### Requirement: Sample odds snapshots

`SampleSoccerOdds.to_snapshots` SHALL return one `preplay` row at time zero per match and provider, for the providers
`market_average` and `market_maximum`, with the prices of `moneyline_home_regulation`, `moneyline_draw_regulation`,
`moneyline_away_regulation`, `total_over_regulation` and `total_under_regulation`, and `total_line_regulation` 2.5.

#### Scenario: Two providers

- **WHEN** a user reads the England 2024 odds through `fetch_payloads` and `to_snapshots`
- **THEN** the providers are `market_average` and `market_maximum`
