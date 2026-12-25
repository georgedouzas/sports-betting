## MODIFIED Requirements

### Requirement: Bettor contract
`BaseBettor(betting_markets=None, init_cash=10000.0, stake=50.0)` SHALL be an abstract scikit-learn multi-output
classifier. A subclass MUST implement `_fit(X, Y, O)` and `_predict_proba(X, O)`, where `O` is the odds or `None`, and
MAY implement `_predict_refund_proba(X, O)`. It SHALL then provide `fit`, `predict_proba`, `predict`, `bet` and `score`,
and work with `backtest` and `BettorGridSearchCV`. A subclass missing either method SHALL raise `TypeError` when
instantiated.

#### Scenario: An incomplete bettor
- **GIVEN** a subclass of `BaseBettor` that implements neither method
- **WHEN** the user instantiates it
- **THEN** a `TypeError` is raised whose message contains `Can't instantiate abstract class`

#### Scenario: A bettor of your own
- **GIVEN** a subclass whose `_fit` stores the mean of `Y` and whose `_predict_proba` returns those rates normalized
- **WHEN** the user fits it on the England sample with `betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']` and calls
  `bet(X, O)`
- **THEN** the result has shape `(380, 3)`

#### Scenario: The defaults are in the signature
- **WHEN** the user reads `OddsComparisonBettor().get_params()`
- **THEN** `init_cash` is `10000.0` and `stake` is `50.0`

### Requirement: Predicted labels
`predict(X, O=None)` SHALL return a boolean array that is `True` where the predicted probability exceeds `0.5`.

#### Scenario: Label shape
- **GIVEN** a bettor fitted with three markets on 380 matches
- **WHEN** the user calls `predict(X)`
- **THEN** the result has shape `(380, 3)`

### Requirement: ClassifierBettor
`ClassifierBettor(classifier, betting_markets=None, init_cash=10000.0, stake=50.0)` SHALL fit a clone of `classifier` on
`X` and the selected `Y` columns, store it as `classifier_`, and derive from its class probabilities each market's win
probability and refund probability by "Refund probabilities". A `classifier` that is not a scikit-learn classifier SHALL
raise `TypeError` at fit. It SHALL ignore `O`, which is optional throughout.

#### Scenario: A regressor is refused
- **WHEN** the user calls `ClassifierBettor(DummyRegressor()).fit(X, Y)`
- **THEN** a `TypeError` is raised whose message contains `` `ClassifierBettor` requires a classifier ``

#### Scenario: The clone is fitted
- **WHEN** the user calls `ClassifierBettor(classifier=DummyClassifier()).fit(X, Y)`
- **THEN** `classifier_` is a fitted `DummyClassifier`
- **AND** the bettor has no `classifier_` before fit

#### Scenario: Fit, predict and bet on extracted data
- **GIVEN** a `ClassifierBettor(DummyClassifier(strategy='prior'))` fitted on training `X`, `Y` and `O`
- **WHEN** the user calls `bet(X_fix, O_fix)` on the fixtures
- **THEN** the result has one row per fixture, one column per market and dtype `bool`

### Requirement: OddsComparisonBettor
`OddsComparisonBettor(alpha=0.05, betting_markets=None, init_cash=10000.0, stake=50.0)` SHALL estimate each market's win
probability as one over its latest odds in `O`, minus `alpha`, clipped at zero, with missing odds as zero. Its refund
probability SHALL be zero, since the odds alone do not say how likely a push is. It MUST receive `O` at fit and at
prediction, or `ValueError` SHALL be raised with `` `OddsComparisonBettor` requires the odds data `O` ``.

#### Scenario: Fit without odds
- **WHEN** the user calls `OddsComparisonBettor().fit(X, Y)`
- **THEN** a `ValueError` is raised whose message contains `` `OddsComparisonBettor` requires the odds data `O` ``

#### Scenario: Any number of markets can be backtested
- **WHEN** the user backtests `OddsComparisonBettor(alpha=0.03, betting_markets=['moneyline_home_regulation'])` on the
  England sample
- **THEN** the results are not empty

#### Scenario: Prediction without odds
- **GIVEN** an `OddsComparisonBettor` fitted on `X`, `Y` and `O`
- **WHEN** the user calls `predict_proba(X)`
- **THEN** a `ValueError` is raised whose message contains `` `OddsComparisonBettor` requires the odds data `O` ``

#### Scenario: One over the odds minus alpha
- **GIVEN** an `OddsComparisonBettor(alpha=0.05)` fitted on `moneyline_home_regulation` alone
- **WHEN** the user calls `predict_proba(X, O)` for a match whose latest home odds are `2.0`
- **THEN** the probability of that match is `0.45`

### Requirement: Predicted win probabilities
`predict_proba(X, O=None)` SHALL raise `NotFittedError` before fit and check that `X` has the fitted feature names. It
SHALL return each selected market's win probability, a half win counting as half, with the shape `(len(X), number of
selected markets)`, and an empty `X` gives zero rows. A `_predict_proba` result of another width SHALL raise
`TypeError`. A moneyline group whose members are all selected SHALL be scaled to sum to one, and a line group SHALL NOT.

#### Scenario: Normalized outcome probabilities
- **GIVEN** a `ClassifierBettor` fitted with the three regulation moneyline markets
- **WHEN** the user calls `predict_proba(X)` on the 380 England matches
- **THEN** the result has shape `(380, 3)` and each row sums to one

### Requirement: Value bets
`bet(X, O)` SHALL raise `NotFittedError` before fit and use, per market, the latest odds column. A market SHALL be a
value bet where its odds times its win probability plus its refund probability exceeds one. Within a complementary
group, a row keeps at most the bet with the highest expected return. It SHALL return a boolean array of one row per
match and one column per selected market, in the order of `betting_markets_`. Odds lacking a selected market SHALL
raise `ValueError`.

#### Scenario: Shape and type
- **GIVEN** a bettor fitted on `X` and `Y`
- **WHEN** the user calls `bet(X, O)`
- **THEN** the result has shape `(len(X), number of selected markets)` and dtype `bool`

#### Scenario: Bet before fit
- **WHEN** the user calls `bet(X, O)` on an unfitted bettor
- **THEN** a `NotFittedError` is raised

#### Scenario: Groups ordered against the markets
- **GIVEN** a bettor whose complementary groups list the regulation totals before the regulation moneyline, while
  `betting_markets_` lists `moneyline_home_regulation` first
- **WHEN** the user calls `bet(X, O)`
- **THEN** the first column is true exactly for the rows where `moneyline_home_regulation` is the value bet

#### Scenario: A likely push is worth less than a win
- **GIVEN** a bettor that predicts, for `total_over_regulation` at odds 1.9, a win probability of 0.45 and a refund
  probability of 0.2
- **WHEN** the user calls `bet(X, O)`
- **THEN** the market is a value bet, since 1.9 times 0.45 plus 0.2 is 1.055

## ADDED Requirements

### Requirement: Alpha of OddsComparisonBettor
`alpha` MUST be a `float`, or `fit` SHALL raise `TypeError`, and MUST lie in `[0.0, 1.0]`, or `fit` SHALL raise
`ValueError`. After fit, `alpha_` SHALL hold the checked value.

#### Scenario: An integer alpha
- **WHEN** the user fits `OddsComparisonBettor(alpha=3)` with `O`
- **THEN** a `TypeError` is raised whose message contains `alpha must be an instance of float`

#### Scenario: An alpha outside the range
- **WHEN** the user fits `OddsComparisonBettor(alpha=1.4)` with `O`
- **THEN** a `ValueError` is raised whose message contains `alpha == 1.4, must be`

### Requirement: Refund probabilities
A bettor's refund probability SHALL be, per match and selected market, the chance the stake comes back, a half refund
counting as half. `_predict_refund_proba(X, O)` SHALL give it, and SHALL default to zero. `ClassifierBettor` SHALL
derive it from the probability `P(v)` of each settled value `v` as `P(0.5) + P(0.75) / 2 + P(0.25) / 2`, and its win
probability as `P(1) + P(0.75) / 2`. A result of another width SHALL make `bet` raise `TypeError`.

#### Scenario: Refunds from quarter classes
- **GIVEN** a `ClassifierBettor` fitted on totals settled `1.0`, `0.75`, `0.5` and `0.25`, at odds 1.9 on both sides
- **WHEN** the user calls `bet(X, O)`
- **THEN** the over, at win probability 0.375 and refund probability 0.5, is a value bet
- **AND** the under, at win probability 0.125 and refund probability 0.5, is not

## REMOVED Requirements

### Requirement: Void shares
**Reason**: The public `predict_void_share` was used by nothing in the library, and "void share" is not a term bettors
use. The refund probability now enters only the value-bet rule, through the private hook of "Refund probabilities".
**Migration**: Remove calls to `predict_void_share`. A bettor of your own renames `_predict_void_share(X)` to
`_predict_refund_proba(X, O)`.

### Requirement: Market name helpers
**Reason**: `derive_market_base` and `find_latest_odds_column` are used only inside the evaluation package, so they
leave the surface and become private.
**Migration**: The base of a column is `column.split('__', maxsplit=1)[0]`. A bettor reads the latest odds of its
markets through `bet` and `predict_proba(X, O)`, so a caller no longer needs to find the column.

### Requirement: Odds types and alpha of OddsComparisonBettor
**Reason**: `O` always holds a single provider, so `odds_types` only ever had one value to choose. The `alpha` part of
the requirement moves to "Alpha of OddsComparisonBettor".
**Migration**: Remove `odds_types` from `OddsComparisonBettor(...)`. To compare against another provider, extract the
data with that `odds_type`.
