# Design

## Context

`sportsbet.evaluation` has four private modules. `_base.py` holds the odds-column helpers, the staking strategies, the
bettor, the bankroll helpers and save and load. `_rules.py` holds `OddsComparisonBettor` and `_model_selection.py`
holds `backtest` and `BettorGridSearchCV`. The modules reach into each other's private helpers, and the bankroll walk
runs twice, once in `score` and once in the backtest's `_fit_bet`.

The dataloader puts no odds in `X`. A bettor reads odds only from `O`, which always holds one provider.

## Goals / Non-Goals

**Goals:**

- One module per concern, with no module reaching past another module's role.
- A bettor that gets the odds as an argument instead of through a class flag.
- A grid search that is a bettor without fighting `GridSearchCV`.
- One bankroll walk.

**Non-Goals:**

- No change to what a backtest measures, to the staking strategies' arithmetic, or to the value-bet rule.
- No change to the MCP tools. The builder namespace keeps the same names.

## Decisions

### Module layout

| Module | Holds |
| --- | --- |
| `_staking.py` | `BaseStaking`, `FixedStaking`, `ProportionalStaking`, `KellyStaking` |
| `_utils.py` | `_check_is_dataframe` and `_compute_sharpe_ratio`, the helpers `_bettor.py` and `_backtest.py` share |
| `_bettor.py` | `BaseBettor`, with the odds-column helpers, the stake check and the bankroll walk as its private methods, and `save_bettor`, `load_bettor` |
| `_classifier.py` | `ClassifierBettor` |
| `_odds_comparison.py` | `OddsComparisonBettor` |
| `_search.py` | `BettorGridSearchCV` |
| `_backtest.py` | `backtest`, `BACKTEST_RESULTS_SCHEMA` and the per-split metrics |

`BaseBettor` moves to `_bettor.py`, not `_base.py`. The constitution says a base module imports no sibling, and the
bettor imports the staking strategies. Merging staking back into a base module would put two concerns in one file.

The helpers in `_utils.py` are private names of the same package, so the modules import them with their underscore.

### The three names leave the surface

`derive_market_base` and `find_latest_odds_column` become private methods of `BaseBettor`. `BACKTEST_RESULTS_SCHEMA`
stays a public-named constant in `_backtest.py`, but is no longer re-exported. The constitution counts a name the tests
reach as used, so the tests that import these three names are rewritten to check the same behavior through `fit`,
`bet` and `backtest`. Then nothing outside the package reaches them.

### Odds are an argument of prediction

`predict_proba(X, O=None)` and `predict(X, O=None)` pass `O` to the abstract `_predict_proba(X, O)`, and `bet` also
passes it to the optional `_predict_refund_proba(X, O)`. `bet` and `score` already have `O`, and pass it on.
A bettor that does not use odds ignores `O`.

The alternative was to keep `predict_proba(X)` and let a bettor that needs odds merge them into `X`. That is what
`_APPEND_ODDS` did, and it made the fitted feature names depend on the odds columns.

### OddsComparisonBettor without odds types

Its fit checks `alpha` and that `O` is given. Its `_predict_proba(X, O)` reads, for each selected market, the latest
odds column that `BaseBettor` already learns as `feature_names_odds_`, and returns `1 / odds - alpha`, clipped at zero,
with missing odds as zero. `odds_types`, `odds_types_` and `output_keys_` go.

### The grid search is a bettor that runs a search inside

```
BettorGridSearchCV(BaseBettor)
  __init__(estimator, param_grid, *, scoring, n_jobs, refit, cv, verbose, pre_dispatch, error_score,
           return_train_score)
  _fit(X, Y, O)        builds GridSearchCV(clone(estimator), ...) and fits it on X, Y and O
                       learns best_estimator_, best_params_, best_score_, cv_results_, n_splits_
                       takes betting_markets_, feature_names_out_, feature_names_odds_, complementary_events_,
                       settled_values_, init_cash_ and staking_ from best_estimator_
  _predict_proba(X, O)      returns best_estimator_._predict_proba(X, O)
  _predict_refund_proba(X, O) returns best_estimator_._predict_refund_proba(X, O)
```

`BaseBettor.fit` validates the data and calls `_fit`, and `predict_proba`, `bet`, `score` and the bankroll then work as
for any bettor. The search has no `betting_markets`, `init_cash` or `stake` of its own, since the grid may tune them.
So `BaseBettor` reads its settings through one private method that the search overrides to select every market of `Y`
before the inner search runs.

With `scoring=None` the inner search routes `O` to `fit` and `score`. The search sets the requests on its clone of the
estimator, and runs the inner fit inside `sklearn.config_context(enable_metadata_routing=True)`. The user's bettor and
the global configuration are left as they were. With a `scoring` given, a local wrapper restricts `Y` to the candidate's
selected markets, as now.

The alternative was to keep the `GridSearchCV` parent and drop `BaseBettor`. A search would then not be a bettor, and
`backtest` would need a special case for it.

### One bankroll walk

`BaseBettor` gets a private method that, from `X`, `Y` and `O`, predicts the value bets, computes their unit returns,
and walks the bankroll with `staking_`. It returns the stakes, the unit returns, where a bet was placed, and the
end-of-day cash. `score` turns that into the Sharpe ratio, and `backtest` into its metrics. The backtest calls a
private method of the bettor, which is a call inside one package.

### The refund probability is a private hook

A line that can tie, such as a total of 2.0 or a quarter line, refunds all or half of the stake on a push. The value-bet
rule counts that refund, as odds times the win probability plus the refund probability. Only `ClassifierBettor` knows
the refund probability, from its classes, and the default is zero. The public `predict_void_share` returned it, but
nothing called it, so it goes, and the hook `_predict_void_share` becomes `_predict_refund_proba`. "Refund" is the word
a bettor uses, where "void share" was ours.

### Smaller points

- `TOL` becomes the module constant `PROBABILITY_TOLERANCE` in `_bettor.py`, and `QUARTERS` becomes
  `QUARTERS_PER_UNIT` in `_classifier.py`. `COMPLEMENTARY_EVENTS` stays a `ClassVar`, since a user sets it.
- `BaseStaking._check_params` becomes the public `check_params`, since `_bettor.py` calls it.
- `_validate_X_Y` and `_validate_X_O` become `_check_targets` and `_check_odds`, so they no longer need a `noqa`. The
  long `_check` is split into the market, cash and stake checks and the learned feature names.

## Risks / Trade-offs

- [The prediction signatures change for a user's own bettor] → `_predict_proba(X)` becomes `_predict_proba(X, O)`. The
  user guide and the custom-bettor example show the new signature, and the changelog marks it as breaking.
- [Learned settings are copied from the best bettor] → The copy happens in one place in `_fit`, and a test checks that
  the search bets exactly as `best_estimator_` does.
