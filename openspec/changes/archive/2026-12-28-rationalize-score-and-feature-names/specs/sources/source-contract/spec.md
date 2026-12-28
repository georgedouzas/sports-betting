## MODIFIED Requirements

### Requirement: Statistics carry scores, not outcomes

A statistics source MUST carry the running score as `home_score` and `away_score` on its in-play and post-play rows,
the post-play one being the whole match with overtime and extra time. It SHALL carry each period score of "Score
columns" on the row of the moment the period ends, its in-play row there or else its post-play row. It MUST NOT carry a
column named as a market of the market model, since the dataloader settles those markets.

#### Scenario: No outcome columns

- **WHEN** the football-data statistics are transformed
- **THEN** no column is named `moneyline_home_regulation`

#### Scenario: The post-play score counts overtime

- **WHEN** a basketball game level at 80 after the fourth quarter is won 90 to 85 in overtime
- **THEN** its post-play `home_score` is 90 and its `home_score_regulation`, where supplied, is 80

#### Scenario: A half carried where it ends

- **WHEN** a soccer source reads a match with a half-time score
- **THEN** the half-time score is the `home_score` of its in-play row at 45 minutes, and its post-play row carries no
  `home_score_first_half`

### Requirement: Score columns

A statistics source SHALL name the score of a period `home_score_<period>` and `away_score_<period>`, with a period
of the market model. It SHALL supply the periods its feed records and no derived period, and it MUST NOT supply a
`game` score where the feed does not say whether overtime was played.

#### Scenario: Quarters, not halves

- **WHEN** a basketball source reads a feed that records the four quarters and the extra periods
- **THEN** its post-play rows carry `home_score_first_quarter` to `home_score_fourth_quarter` and
  `home_score_overtime`, and no `home_score_first_half`
