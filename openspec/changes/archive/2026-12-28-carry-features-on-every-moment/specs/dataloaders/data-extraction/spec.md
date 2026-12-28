## MODIFIED Requirements

### Requirement: Layout is derived from the data
The dataloader SHALL derive the layout from the snapshots. The odds providers SHALL come from the `provider` column.
The markets SHALL be the odds value columns. The features SHALL be the statistics value columns. A statistics column
whose non-null values are constant within every match SHALL be fixed, and SHALL take for each match the value of the
first moment that carries it. Any other statistics column, and every odds column, SHALL be time varying.

#### Scenario: Providers and markets come from the odds
- **GIVEN** a source whose odds carry one provider `acme` and one value column `moneyline_home_regulation`
- **WHEN** the user extracts training data with `odds_type='acme'`
- **THEN** `odds_types_` is `['acme']`
- **AND** `Y` has the single column `moneyline_home_regulation__postplay__0min`
- **AND** `O` has the single column `acme__moneyline_home_regulation__preplay__0min`

#### Scenario: A fixed feature of a match without an in-play row
- **GIVEN** statistics whose `home_form` is 1.5 on every row of two matches, and only the first match has an in-play
  row
- **WHEN** the user calls `extract_train_data()`
- **THEN** `X` has the single feature column `home_form`, and it is 1.5 for both matches
