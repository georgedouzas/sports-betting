## MODIFIED Requirements

### Requirement: Sample statistics snapshots

`SampleSoccerStatsSource.get_data` SHALL return, for each of the 380 matches of a league, a `preplay` row at time zero,
an `inplay` row at 45 minutes with the half-time score, and a `postplay` row at time zero with the full-time score.
Every row MUST carry `home_league_points_avg` and `away_league_points_avg`. The in-play and post-play rows MUST carry
`home_score` and `away_score`, and the post-play row `home_score_regulation` and `away_score_regulation`.

#### Scenario: Three moments

- **WHEN** a user reads the England 2024 statistics with `get_data`
- **THEN** the event statuses are `inplay`, `postplay` and `preplay`

#### Scenario: Form on every moment

- **WHEN** a user reads the England 2024 statistics with `get_data`
- **THEN** the three rows of each match carry the same `home_league_points_avg`
