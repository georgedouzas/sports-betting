# Spec Delta

## MODIFIED Requirements

### Requirement: Predicted win probabilities
`predict_proba(X, O=None)` SHALL raise `NotFittedError` before fit, check the fitted feature names and return each
selected market's win probability, a half win counting as half, of shape `(len(X), number of selected markets)`. A
`_predict_proba` result of another width SHALL raise `TypeError`. A fully selected group SHALL be scaled to sum to the
number of its winning sides, two for a double chance and one otherwise, and a line or correct score group SHALL NOT.

#### Scenario: Normalized outcome probabilities
- **GIVEN** a `ClassifierBettor` fitted with the three regulation moneyline markets
- **WHEN** the user calls `predict_proba(X)` on the 380 England matches
- **THEN** the result has shape `(380, 3)` and each row sums to one

#### Scenario: A double chance sums to two
- **GIVEN** a bettor fitted with the three regulation double chance markets
- **WHEN** the user calls `predict_proba(X)`
- **THEN** each row sums to two

#### Scenario: Correct scores are left as predicted
- **GIVEN** a bettor whose `_predict_proba` returns 0.1 and 0.08 for `correct_score_1_0_regulation` and
  `correct_score_2_1_regulation`
- **WHEN** the user calls `predict_proba(X)`
- **THEN** it returns 0.1 and 0.08
