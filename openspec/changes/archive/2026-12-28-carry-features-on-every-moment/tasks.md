# Tasks

## 1. Dataloader

- [x] 1.1 Add a dataloader test with a fixed `home_form` of 1.5 on every row of two matches, only the first having an
  in-play row, and assert `X['home_form']` is 1.5 for both. Verify: it fails before the change, the second match
  reading missing
- [x] 1.2 In `DataLoader._pivot_features`, order the moment columns of a fixed feature by status rank and time and take
  the first non-missing value of each match. Verify: the test of 1.1 and the dataloader tests pass

## 2. Sources

- [x] 2.1 In `_football_data._build_snapshots`, select the feature columns for the in-play and post-play frames.
  Verify: a football-data test asserts the three rows of Chelsea's second match carry `home_league_points_avg` 0
- [x] 2.2 In `_basketball._build_snapshots`, merge the form onto the games once and build the pre-play and post-play
  frames from it. Verify: the NBA and EuroLeague tests assert the post-play row of the second game carries the same
  `home_score_for_avg` as its pre-play row
- [x] 2.3 Rewrite `England_1_2024_stats.csv.gz` and `Spain_1_2024_stats.csv.gz` with the features on every row, with a
  zero modification time. Verify: a sample test asserts the three rows of each match carry the same
  `home_league_points_avg`, and the dataloader's `X` from the sample source is unchanged

## 3. Documentation and gate

- [x] 3.1 Update the snapshot description in `docs/overview/user_guide/dataloader.md` and the source docstrings that
  say the features sit on the pre-play row. Verify: `grep -rn "pre-play row" src docs` finds no claim that only the
  pre-play row carries the features
- [x] 3.2 Run the gate in order, formatting twice, checks, the strict documentation build without `ODDS_API_KEY`, then
  the tests. Verify: every nox session summary line reports success
