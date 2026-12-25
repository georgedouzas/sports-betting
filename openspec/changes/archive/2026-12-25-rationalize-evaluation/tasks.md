## 1. Modules

- [x] 1.1 Move the staking classes to `_staking.py`, and rename `_check_params` to `check_params`
- [x] 1.2 Move `_check_is_dataframe` and `_compute_sharpe_ratio` to `_utils.py`
- [x] 1.3 Move `BaseBettor`, `save_bettor` and `load_bettor` to `_bettor.py`, with the odds-column helpers as private
  methods, and delete `_base.py`
- [x] 1.4 Rename `_rules.py` to `_odds_comparison.py`
- [x] 1.5 Split `_model_selection.py` into `_backtest.py` and `_search.py`
- [x] 1.6 Stop re-exporting `derive_market_base`, `find_latest_odds_column` and `BACKTEST_RESULTS_SCHEMA`

## 2. Bettor

- [x] 2.1 Put `init_cash=10000.0` and `stake=50.0` in the signatures of every bettor
- [x] 2.2 Pass `O` through `predict_proba` and `predict` to `_predict_proba(X, O)`, and remove `_APPEND_ODDS`
- [x] 2.3 Rename `_validate_X_Y` and `_validate_X_O` to `_check_targets` and `_check_odds`, and split `_check`
- [x] 2.4 Move the bankroll walk into one `BaseBettor` method that `score` and `backtest` call
- [x] 2.5 Replace `TOL` and `QUARTERS` with the module constants `PROBABILITY_TOLERANCE` and `QUARTERS_PER_UNIT`
- [x] 2.6 Remove the public `predict_void_share`, and rename the hook `_predict_void_share` to
  `_predict_refund_proba(X, O)`

## 3. Bettors

- [x] 3.1 Make `ClassifierBettor` take `_predict_proba(X, O)` and `_predict_refund_proba(X, O)`
- [x] 3.2 Remove `odds_types` from `OddsComparisonBettor`, require `O`, and predict from `feature_names_odds_`
- [x] 3.3 Rebuild `BettorGridSearchCV` as a `BaseBettor` that runs a `GridSearchCV` inside, with routing scoped to the
  inner fit and the learned settings taken from `best_estimator_`

## 4. Tests

- [x] 4.1 Split `tests/evaluation` to follow the new modules one to one
- [x] 4.2 Replace the tests of the three names that leave the surface with tests of the same behavior through `fit`,
  `bet` and `backtest`
- [x] 4.3 Add tests for the scenarios this change adds: defaults in the signature, prediction without odds, one over
  the odds minus alpha, a search is a bettor, the user's bettor is left unchanged, the bets of the best bettor, and a
  strategy checks its parameters

## 5. Docs and gate

- [x] 5.1 Update `docs/overview/user_guide/bettor.md` and the modelling examples: no `odds_types`, the new
  `_predict_proba(X, O)` signature, and `predict_proba(X, O)` where a bettor reads odds
- [x] 5.2 Update the docstrings and their examples in every evaluation module
- [x] 5.3 Run the full gate: formatting, checks, the strict documentation build, then tests
