## MODIFIED Requirements

### Requirement: BettorGridSearchCV wraps a bettor
`BettorGridSearchCV(estimator, param_grid, *, scoring=None, n_jobs=None, refit=True, cv=TimeSeriesSplit(n_splits=3),
verbose=0, pre_dispatch='2*n_jobs', error_score=np.nan, return_train_score=False)` SHALL be a `BaseBettor` whose fit
runs a scikit-learn `GridSearchCV` over `param_grid` on a clone of `estimator`. `estimator` MUST be a `BaseBettor`, or
`fit` SHALL raise `TypeError`. `cv` MUST be a `TimeSeriesSplit`, or `fit` SHALL raise `TypeError`.

#### Scenario: An estimator that is not a bettor
- **WHEN** the user calls `BettorGridSearchCV(DummyClassifier(), {}).fit(X, Y, O)`
- **THEN** a `TypeError` is raised whose message contains `` `BettorGridSearchCV` requires a bettor as estimator ``

#### Scenario: A cross-validator that is not a TimeSeriesSplit
- **WHEN** the user calls `BettorGridSearchCV(OddsComparisonBettor(), {}, cv=KFold()).fit(X, Y, O)`
- **THEN** a `TypeError` is raised whose message contains `` Parameter `cv` ``

#### Scenario: A search is a bettor
- **WHEN** the user creates `BettorGridSearchCV(OddsComparisonBettor(), {'alpha': [0.02, 0.05]})`
- **THEN** it is an instance of `BaseBettor`

#### Scenario: The user's bettor is left unchanged
- **GIVEN** a bettor passed as `estimator`
- **WHEN** the user fits the search on `X`, `Y` and `O`
- **THEN** the bettor requests no metadata for `fit` or `score` afterwards
- **AND** scikit-learn's metadata routing is as it was before the fit

### Requirement: Grid search exposes the best bettor
After fit with refit, the search SHALL hold `best_estimator_`, `best_params_`, `best_score_`, `cv_results_` and
`n_splits_`, and SHALL take its learned bettor settings, `betting_markets_`, `feature_names_out_`, `init_cash_` and
`staking_`, from `best_estimator_`. Its predictions SHALL be those of `best_estimator_`. `predict_proba`, `predict` and
`bet` SHALL raise `NotFittedError` before fit, and `classes_` SHALL raise `AttributeError`.

#### Scenario: Markets of the best bettor
- **GIVEN** a search over `betting_markets` in `[None, ['moneyline_draw_regulation'], ['moneyline_home_regulation', 'moneyline_away_regulation']]` with `TimeSeriesSplit(2)`
- **WHEN** the user fits it on `X`, `Y` and `O`
- **THEN** `n_splits_` is 2
- **AND** `betting_markets_` and `feature_names_out_` equal those of `best_estimator_`
- **AND** `cv_results_['params']` has three entries

#### Scenario: Strategy of the best bettor
- **GIVEN** a search over `stake` in `[FixedStaking(), KellyStaking()]`
- **WHEN** the user fits it on `X`, `Y` and `O`
- **THEN** `staking_` equals the `staking_` of `best_estimator_`

#### Scenario: The bets of the best bettor
- **GIVEN** a search fitted on `X`, `Y` and `O`
- **WHEN** the user calls `bet(X, O)`
- **THEN** it equals `best_estimator_.bet(X, O)`
