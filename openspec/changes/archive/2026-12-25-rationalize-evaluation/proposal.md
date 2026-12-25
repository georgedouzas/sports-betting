# Proposal

## Why

The evaluation package grew without a plan. `_base.py` is 915 lines and holds four concerns: odds-column parsing, the
staking strategies, the bettor, and the bankroll that `backtest` and `score` each run separately. The grid search
inherits from both `GridSearchCV` and `BaseBettor`, so most of its code overrides what one parent does for the other.
And `OddsComparisonBettor` only sees the odds because a hidden class flag merges `O` into `X`.

## What Changes

- Split the package into one module per concern: `_staking.py`, `_bettor.py`, `_classifier.py`,
  `_odds_comparison.py` (was `_rules.py`), `_backtest.py`, and `_search.py` (`_model_selection.py` is split in two).
  `_base.py` goes.
- **BREAKING** `derive_market_base` and `find_latest_odds_column` become private, and `BACKTEST_RESULTS_SCHEMA` stops
  being exported.
- **BREAKING** A bettor gets the odds directly: `predict_proba(X, O=None)` and `predict(X, O=None)`, and the abstract
  `_predict_proba(X, O)`. The `_APPEND_ODDS` flag and the merge of `O` into `X` go.
- **BREAKING** The public `predict_void_share` goes, since nothing in the library used it. The optional hook
  `_predict_void_share(X)` becomes `_predict_refund_proba(X, O)`, the chance the stake comes back, which only the
  value-bet rule reads.
- **BREAKING** `OddsComparisonBettor` loses `odds_types` and `odds_types_`, since `O` always holds a single provider.
  It estimates each market's probability from that market's latest odds. It requires `O` at fit and at prediction.
- **BREAKING** `BettorGridSearchCV` is a `BaseBettor` that runs a `GridSearchCV` inside, instead of inheriting from
  it. Its constructor and its `best_estimator_`, `best_params_`, `best_score_`, `cv_results_` and `n_splits_` stay the
  same. Metadata routing is switched on only while the inner search runs, and the user's bettor is left unchanged.
- **BREAKING** `BaseBettor(betting_markets=None, init_cash=10000.0, stake=50.0)` puts the defaults in the signature
  instead of behind `None`, and so does every bettor.
- The bankroll walk runs in one `BaseBettor` method, which `score` and `backtest` both call.
- `TOL` and `QUARTERS` become module constants. `BaseStaking._check_params` becomes the public `check_params`, since
  the bettor calls it from another module.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `evaluation/bettors`: the contract passes `O` to the prediction methods, the defaults sit in the signature, the
  market name helpers leave the surface, `OddsComparisonBettor` loses `odds_types`, and the void share becomes a
  private refund probability.
- `evaluation/backtesting`: the grid search is a bettor that runs a search inside, and its learned settings come from
  the best bettor.
- `evaluation/staking`: a strategy checks its parameters through the public `check_params`.

## Impact

- Code: every module in `src/sportsbet/evaluation`. The MCP builder namespace is unchanged.
- Tests: `tests/evaluation` follows the new modules one to one. The tests of the two market name helpers and of
  `BACKTEST_RESULTS_SCHEMA` check the same behavior through `bet`, `fit` and `backtest`.
- Docs: `docs/overview/user_guide/bettor.md` and the modelling examples lose `odds_types` and show `predict_proba(X, O)`
  where a bettor reads odds.
