[scikit-learn]: <https://scikit-learn.org>
[GridSearchCV]: <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html>
[TimeSeriesSplit]: <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html>
[decision tree classifier]: <https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html>

# Bettor

A bettor turns probabilities into bets. The library ships three.

* [`OddsComparisonBettor`][sportsbet.evaluation.OddsComparisonBettor] bets by comparing the odds of different providers.
* [`ClassifierBettor`][sportsbet.evaluation.ClassifierBettor] bets with a [scikit-learn] classifier.
* [`BettorGridSearchCV`][sportsbet.evaluation.BettorGridSearchCV] tunes a bettor's parameters by cross-validated search.

## Betting strategy

A betting strategy looks for value bets. A value bet is an event where the bookmaker underestimates the probability of
the outcome. The true probability is unknown, so the bettor compares its own estimate with the bookmaker's. A bet is a
value bet when the bettor gives the outcome a higher probability than the odds imply.

A line market can also push, or settle half won or half lost on a quarter line, and then part of the stake comes back.
So a bettor predicts two things per market: the win probability, a half win counting as half, and the refund
probability, the chance the stake comes back, a half refund counting as half. A market is a value bet when its odds
times its win probability, plus its refund probability, exceed one. A total at odds 1.9 with a win probability of 0.45
and a refund probability of 0.2 is worth 1.055, a value bet, though 1.9 times 0.45 alone is not.

## Initialization

Every bettor takes three parameters from the base class.

* `betting_markets`: the markets to bet on, as a list of market base names such as `['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']` or
  `['total_over_regulation', 'total_under_regulation']`. When it is `None`, the default, every market in the targets is used.
* `init_cash`: the starting bankroll for the backtest cash simulation. Defaults to `10000.0`.
* `stake`: how much to stake on each value bet, as a number staked on every bet or a staking strategy. Defaults to
  `50.0`. See [Staking](#staking).

```python exec="1" source="block" result="text" session="bettor"
from sportsbet.evaluation import OddsComparisonBettor
bettor = OddsComparisonBettor(betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation'], init_cash=10000.0, stake=50.0)
assert bettor.betting_markets == ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']
```

Each bettor adds its own parameters on top of these.

* [`ClassifierBettor`][sportsbet.evaluation.ClassifierBettor] adds `classifier`, any [scikit-learn] classifier with
  `fit` and `predict_proba`.
* [`OddsComparisonBettor`][sportsbet.evaluation.OddsComparisonBettor] adds `alpha`, a margin it subtracts from the
  probability the odds imply, where larger values bet less often.

The example below uses a classifier bettor built around a [decision tree classifier]. The features include categorical
columns (`league`, `home_team`, `away_team`) and columns with missing values, so the classifier goes in a pipeline that
encodes and imputes them.

```python exec="1" source="block" result="text" session="bettor"
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sportsbet.evaluation import ClassifierBettor
classifier = make_pipeline(
    make_column_transformer(
        (OneHotEncoder(handle_unknown='ignore'), ['league', 'home_team', 'away_team']),
        remainder='passthrough',
    ),
    SimpleImputer(),
    DecisionTreeClassifier(random_state=0),
)
bettor = ClassifierBettor(classifier=classifier, betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation'])
```

The data is the sample the library ships with, so everything runs offline.

```python exec="1" source="block" result="text" session="bettor"
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource
dataloader = DataLoader(
    param_grid={'league': ['England']},
    stats=SampleSoccerStatsSource(),
    odds=SampleSoccerOddsSource(),
    odds_type='market_average',
)
X_train, Y_train, O_train = dataloader.extract_train_data()
```

It is a real Premier League season, frozen, read from the bundled files on your disk. The season is finished, so it has
no fixtures, and everything below runs on the training data. To bet on upcoming matches, apply the same bettor to the
`extract_fixtures_data()` of a live source such as [`FootballDataStatsSource`][sportsbet.sources.FootballDataStatsSource].

## Implementation

Bettors implement these public methods.

* `fit` fits the model to the input data `X`, the multi output targets `Y` and optional odds `O`.
* `predict` predicts the class labels of betting events.
* `predict_proba` predicts the class probabilities of betting events.
* `bet` returns the value bets.
* `score` returns the annual Sharpe ratio of the predicted value bets.

The `backtest` function computes backtesting statistics for a bettor over historical data. All of the methods above use
two private methods, `_fit` and `_predict_proba`, so a new betting model is easy to write. `_fit` learns from historical
data, and `_predict_proba` returns the class probabilities.

### Writing your own bettor

Subclass [`BaseBettor`][sportsbet.evaluation.BaseBettor] and implement those two. You get value bets, backtesting and
hyperparameter search for free.

```python exec="1" source="block" result="text" session="bettor"
import numpy as np
from sportsbet.evaluation import BaseBettor


class HomeAdvantageBettor(BaseBettor):
    """A bettor that always likes the home side a little more than the market does."""

    def __init__(self, edge=0.05, betting_markets=None):
        super().__init__(betting_markets=betting_markets)
        self.edge = edge

    def _fit(self, X, Y, O):
        self.rates_ = Y.mean(axis=0).to_numpy()      # how often each market came in
        return self

    def _predict_proba(self, X, O):
        markets = list(self.betting_markets_)
        probabilities = np.tile(self.rates_, (len(X), 1))
        if 'moneyline_home_regulation' in markets:
            probabilities[:, markets.index('moneyline_home_regulation')] += self.edge
        for event in self.complementary_events_:
            if not set(markets).issuperset(event):
                continue
            outcomes = [markets.index(market) for market in event]
            probabilities[:, outcomes] /= probabilities[:, outcomes].sum(axis=1, keepdims=True)
        return probabilities
```

`_predict_proba` receives the odds `O` as well, or `None` when the caller gives none, and this bettor ignores them.
`complementary_events_` comes from the market names, so the same bettor renormalises over three moneyline sides in soccer
and two in basketball, from the columns alone. A bettor that knows how likely a push is also implements
`_predict_refund_proba`, which otherwise returns zero. See
[complementary events](#which-markets-are-mutually-exclusive-is-derived-from-the-data).

## Fitting the model

You fit the bettor to `(X_train, Y_train)` with `fit`. When it fits, the bettor takes from `(X_train, Y_train)` whatever
it uses at prediction time, whether or not that is a machine learning model.

```python exec="1" source="block" result="text" session="bettor"
bettor.fit(X_train, Y_train)
```

The bettor stores the selected markets as their base names.

```python exec="1" source="block" result="text" session="bettor"
assert bettor.betting_markets_.tolist() == ['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']
```

## Predicting class labels

Once the bettor is fitted, you predict class labels with `predict`.

```python exec="1" source="block" result="text" session="bettor"
predictions = bettor.predict(X_train)
assert predictions.shape == (380, 3)
```

There are 380 training matches and three selected markets, so the result is `(380, 3)`. The target columns of the
training data show every market that is modelled.

```python exec="1" source="block" result="text" session="bettor"
assert Y_train.columns.tolist() == [
    'moneyline_home_regulation__postplay__0min',
    'moneyline_draw_regulation__postplay__0min',
    'moneyline_away_regulation__postplay__0min',
    'total_over_regulation__postplay__0min',
    'total_under_regulation__postplay__0min'
]
```

Value bets come from comparing the predicted probabilities to the odds matrix `O`, so the probabilities matter more than
the labels.

## Predicting class probabilities

You predict win probabilities with `predict_proba`. There is one probability per selected market. For the sides of a
moneyline, such as `moneyline_home_regulation`, `moneyline_draw_regulation` and `moneyline_away_regulation`, the bettor
normalises the probabilities to sum to one. The sides of a line market are not normalised, since a push wins neither.

```python exec="1" source="block" result="text" session="bettor"
probabilities = bettor.predict_proba(X_train)
assert probabilities.shape == (380, 3)
assert abs(probabilities.sum(axis=1)[0] - 1.0) < 1e-6
```

### Which markets are mutually exclusive is derived from the data

Nothing is named in advance. [`group_markets`][sportsbet.core.group_markets] reads the market names your data carries.
The markets of one kind and one period are complementary, whatever the line and whatever the sport.

* `total_over_regulation` and `total_under_regulation` are complementary at whatever the line is, 2.5 goals or 220.5
  points. The line is a feature, not part of the name.
* The moneyline of a match is whichever of its home, draw and away sides the data has.

That second rule comes from the data. `moneyline_home_game` and `moneyline_away_game` are complementary in a sport
without a draw, and `moneyline_draw_regulation` joins the home and away sides in a sport with one. The columns tell the
function which sport this is.

```python exec="1" source="block" result="text" session="bettor"
from sportsbet.core import group_markets

soccer = [
    'moneyline_home_regulation',
    'moneyline_draw_regulation',
    'moneyline_away_regulation',
    'total_over_regulation',
    'total_under_regulation',
]
assert group_markets(soccer) == [soccer[:3], soccer[3:]]

basketball = ['moneyline_home_game', 'moneyline_away_game', 'total_over_first_quarter', 'total_under_first_quarter']
assert group_markets(basketball) == [basketball[:2], basketball[2:]]
```

A bettor can override it with `COMPLEMENTARY_EVENTS` on its class. That is how a market outside the market model, such
as `btts_yes` and `btts_no`, belongs to a group.

## Predicting value bets

The fitted bettor predicts the value bets with `bet`, which returns one boolean column per selected market. You can join
these with the identity columns of `X_train`.

```python exec="1" source="block" result="text" session="bettor"
import pandas as pd
markets = bettor.betting_markets_.tolist()
value_bets = pd.concat(
    [
        X_train.reset_index()[['date', 'home_team', 'away_team']],
        pd.DataFrame(bettor.bet(X_train, O_train), columns=markets),
    ],
    axis=1,
).set_index('date')
assert value_bets.columns.tolist() == ['home_team', 'away_team', 'moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']
assert len(value_bets) == len(X_train)
```

## Backtesting

The `backtest` function evaluates a bettor's strategy over the training data tuple `(X_train, Y_train, O_train)`.

```python exec="1" source="block" result="text" session="bettor"
from sportsbet.evaluation import backtest
backtesting_results = backtest(bettor, X_train, Y_train, O_train)
```

It takes six further parameters.

* `cv`: a [scikit-learn] [TimeSeriesSplit] giving the successive train and test splits. `None`, the default, uses a
  default `TimeSeriesSplit`.
* `n_jobs`: the number of CPU cores for the parallel runs. `-1`, the default, uses all of them.
* `verbose`: the verbosity level.
* `n_resamples`: the number of bootstrap resamples behind the confidence intervals of the yields. `0`, the default,
  reports no interval.
* `confidence_level`: the confidence level of the intervals, strictly between 0 and 1. Defaults to `0.95`.
* `random_state`: the seed of the resampling. The same seed gives the same intervals whatever `n_jobs` is.

```python exec="1" source="block" result="text" session="bettor"
from sklearn.model_selection import TimeSeriesSplit
backtesting_results = backtest(bettor, X_train, Y_train, O_train, cv=TimeSeriesSplit(2), n_jobs=1)
```

The results are indexed by the training and testing periods. They carry overall metrics and per-market metrics. The
per-market metrics are labelled by the market base names. `Number of bets`, `Yield percentage per bet` and `Sharpe ratio
(unit stakes)` stake one unit on every value bet, so they measure the model alone. `Total staked`, `Yield percentage`,
`ROI percentage`, `Final cash`, `Max drawdown percentage` and `Sharpe ratio` run a bankroll through each test split
with the bettor's staking strategy, so they measure the model and the way it stakes. A bet that settles void returns
its stake, so it counts as a bet with a unit return of zero.

```python exec="1" source="block" result="text" session="bettor"
assert backtesting_results.index.names == [
    'Training start',
    'Training end',
    'Testing start',
    'Testing end'
]
assert backtesting_results.columns.tolist() == [
    'Number of betting days',
    'Number of bets',
    'Yield percentage per bet',
    'Total staked',
    'Yield percentage',
    'ROI percentage',
    'Final cash',
    'Max drawdown percentage',
    'Sharpe ratio',
    'Sharpe ratio (unit stakes)',
    'Number of bets (moneyline_home_regulation)',
    'Number of bets (moneyline_draw_regulation)',
    'Number of bets (moneyline_away_regulation)',
    'Yield percentage per bet (moneyline_home_regulation)',
    'Yield percentage per bet (moneyline_draw_regulation)',
    'Yield percentage per bet (moneyline_away_regulation)'
]
```

### Confidence intervals

A yield of 4% on 150 bets is well inside what luck produces. With `n_resamples` above zero, `Yield percentage per bet`
and `Yield percentage` are each followed by the lower and the upper bound of a confidence interval.

```python exec="1" source="block" result="text" session="bettor"
results = backtest(
    bettor, X_train, Y_train, O_train, cv=TimeSeriesSplit(2), n_jobs=1, n_resamples=1000, random_state=0
)
bounds = ['Yield percentage lower bound', 'Yield percentage upper bound']
print(results[['Number of bets', 'Yield percentage', *bounds]].reset_index(drop=True).to_string())
```

Each resample draws the betting days of a split with replacement, as many as the split has, and takes every bet of each
day it draws, so the bets of one day stay together. `Yield percentage` keeps the stakes the bankroll placed. The bounds
are the percentiles of the yields of the resamples. A resample that draws no bet has no yield, so it is left out.

The interval covers the uncertainty of the outcomes of the bets. It does not cover the choice of the model, so the best
of many models you tried can show an interval above zero by luck, and it says nothing about how the splits differ.

## Scoring

The `score` method returns the annual Sharpe ratio of the daily profit of the value bets predicted for the given data,
staked with the bettor's staking strategy. It is convenient as an optimisation objective, and it is what
`BettorGridSearchCV` ranks candidates by.

```python exec="1" source="block" result="text" session="bettor"
sharpe_ratio = bettor.score(X_train, Y_train, O_train)
```

## Staking

A bettor decides which bets have value. Its staking strategy decides how much to stake on each. The backtest runs a
bankroll through each test split, starting from `init_cash`, one calendar day at a time. On each day the strategy sizes
that day's value bets from the cash at the start of the day. When the stakes add up to more than that cash, they are
scaled down to it, and once the cash runs out nothing more is staked.

The library ships three strategies, all in `sportsbet.evaluation`.

* [`FixedStaking`][sportsbet.evaluation.FixedStaking] stakes `amount` on each value bet. A number given as `stake`
  means this strategy.
* [`ProportionalStaking`][sportsbet.evaluation.ProportionalStaking] stakes `fraction` of the cash on each value bet, so
  the stakes grow and shrink with the bankroll.
* [`KellyStaking`][sportsbet.evaluation.KellyStaking] stakes `fraction` of the Kelly criterion, `(p * o - 1) / (o - 1)`
  of the cash on a bet at probability `p` and odds `o`, capped at `max_fraction` of the cash.

Kelly staking grows a bankroll fastest when the probabilities are right, and ruins it quickly when they are not, which is
why the default stakes half of it and caps each bet at a tenth of the cash.

To write your own, subclass [`BaseStaking`][sportsbet.evaluation.BaseStaking] and implement `compute_stakes`. It is
called once per day with the probabilities, the odds and the value bets of that day's matches, one row per match and one
column per market, and the cash at the start of the day. It returns the stakes in the same shape, zero wherever there is
no value bet.

```python exec="1" source="block" result="text"
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sportsbet.dataloaders import DataLoader
from sportsbet.evaluation import BaseStaking, FixedStaking, KellyStaking, OddsComparisonBettor, backtest
from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource


class EdgeStaking(BaseStaking):
    'Stake ten units per percentage point of expected return, so a bigger edge gets a bigger stake.'

    def compute_stakes(self, probabilities, odds, value_bets, cash):
        return (value_bets * 1000 * (probabilities * odds - 1)).clip(min=0)


dataloader = DataLoader(param_grid={'league': ['England']}, stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource(), odds_type='market_average')
X_train, Y_train, O_train = dataloader.extract_train_data()
columns = ['Number of bets', 'Total staked', 'Yield percentage', 'Final cash', 'Max drawdown percentage', 'Sharpe ratio']
for stake in (FixedStaking(amount=50.0), KellyStaking(fraction=0.5), EdgeStaking()):
    bettor = OddsComparisonBettor(alpha=0.03, stake=stake)
    results = backtest(bettor, X_train, Y_train, O_train, cv=TimeSeriesSplit(2), n_jobs=1)
    print(stake)
    print(results[columns].reset_index(drop=True).round(1).to_string(), end='\n\n')
```

A strategy's parameters are searched like any other, as nested parameters of the bettor's `stake`.

```python exec="1" source="block" result="text" session="bettor"
from sklearn.model_selection import TimeSeriesSplit
from sportsbet.evaluation import BettorGridSearchCV, KellyStaking, OddsComparisonBettor

search = BettorGridSearchCV(
    estimator=OddsComparisonBettor(stake=KellyStaking()),
    param_grid={'stake__fraction': [0.25, 0.5]},
    cv=TimeSeriesSplit(2),
)
```

## Odds comparison bettor

The [`OddsComparisonBettor`][sportsbet.evaluation.OddsComparisonBettor] takes its probabilities straight from the odds,
as one over the latest odds of each market minus `alpha`. It needs the odds matrix `O` at fit time, and when it predicts
probabilities, as `predict_proba(X, O)`.

```python exec="1" source="block" result="text" session="bettor"
from sportsbet.evaluation import OddsComparisonBettor
odds_bettor = OddsComparisonBettor(alpha=0.03, betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation'])
odds_bettor.fit(X_train, Y_train, O_train)
value_bets = odds_bettor.bet(X_train, O_train)
assert value_bets.shape == (380, 3)
assert odds_bettor.predict_proba(X_train, O_train).shape == (380, 3)
```

## Hyperparameter search

[`BettorGridSearchCV`][sportsbet.evaluation.BettorGridSearchCV] tunes a bettor's parameters by cross-validated grid
search, like [scikit-learn]'s [GridSearchCV]. It wraps a bettor as `estimator` and searches the values in `param_grid`,
whose keys are the bettor's parameter names. It is a bettor itself, so it exposes `fit`, `predict`, `predict_proba`,
`bet` and `score`, and it bets, stakes and predicts as the best bettor of the search does. It also takes the usual scikit-learn search parameters, `scoring`, `n_jobs`, `refit`, `cv` and
`verbose`, with `cv` defaulting to a [TimeSeriesSplit]. You use the wrapped bettor like any other bettor, for example
inside `backtest`.

```python exec="1" source="block" result="text" session="bettor"
from sportsbet.evaluation import BettorGridSearchCV, OddsComparisonBettor
from sklearn.model_selection import TimeSeriesSplit
search = BettorGridSearchCV(
    estimator=OddsComparisonBettor(),
    param_grid={'alpha': [0.02, 0.05, 0.1]},
    cv=TimeSeriesSplit(2),
)
backtesting_results = backtest(search, X_train, Y_train, O_train, cv=TimeSeriesSplit(2))
assert 'Number of bets' in backtesting_results.columns
```

## Saving and loading

You can save a fitted bettor to disk and reload it later with `load_bettor`.

```python exec="1" source="block" result="text" session="bettor"
import tempfile
from pathlib import Path
from sportsbet.evaluation import save_bettor, load_bettor
path = str(Path(tempfile.mkdtemp()) / 'bettor.pkl')
save_bettor(bettor, path)
reloaded = load_bettor(path)
assert reloaded.predict(X_train).shape == (380, 3)
```
