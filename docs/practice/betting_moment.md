[pandas Timedelta]: <https://pandas.pydata.org/docs/reference/api/pandas.Timedelta.html>

# The moment you bet

The [theory of value betting](value_betting.md) says what to look for. This page is about the discipline that keeps the
search honest. A model may only ever use what it would actually have known at the instant the bet is placed. Get that
wrong and a backtest turns into a fantasy.

The [dataloader](../overview/user_guide/dataloader.md) turns raw matches into moment aware `X`, `Y` and `O`, and the
[bettor](../overview/user_guide/bettor.md) turns those into a betting strategy. Here they come together end to end,
around the question that matters most once you bet for real. Which data can I actually use, and when?

## The golden rule, train it the way you will use it

The target moment you pass to `extract_train_data` fixes two things at once. What you predict, the outcome at that
moment, and which snapshots become features, every snapshot strictly before it. A feature such as
`home_goals__inplay__45min` is only known once the match has reached the 45 minute mark, so a model may only use
features that will be available at the moment you place the bet.

`extract_fixtures_data` reproduces the exact training columns for upcoming matches, and any snapshot a match has not
reached yet is simply missing (`NaN`). The practical question is always how far the match has progressed when you bet.

* Betting before kick off. Only pre match information exists, so the model uses pre match features only.
* Betting in play. The snapshots up to the current minute exist too, so the model may use in play features up to that
  minute.

This is why using half time data in `X` at training time requires half time data at prediction time. You can only bet on
a match once it has reached half time. You express the betting moment with the
[input horizon](../overview/user_guide/dataloader.md#the-input-horizon), the `input_event_status` and `input_event_time`
arguments of `extract_train_data`, and it is applied to both the training and the fixtures data, so the two never fall
out of step.

## Betting before kick-off

Before a match starts, the only thing known about it is its identity and its pre match features. The in play snapshots
do not exist yet.

You do not have to arrange that, and this is the part worth understanding. The odds decide it. A bet is placed at the
moment its price is quoted, so the features are capped at that moment automatically. The free feed publishes the price
offered before kick off, so a model trained on it is handed pre match features and nothing else. The half time score is
not available to a bet struck before the match, and asking for it is refused rather than quietly granted.

```python exec="1" source="block" result="text" session="betting-moment"
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import SampleSoccerOddsSource, SampleSoccerStatsSource

dataloader = DataLoader(
    param_grid={'league': ['England']},
    stats=SampleSoccerStatsSource(),
    odds=SampleSoccerOddsSource(),
    odds_type='market_average',
)
X_train, Y_train, O_train = dataloader.extract_train_data()

# The odds are pre-match, so no in-play snapshot reaches the features.
assert not [col for col in X_train.columns if '__inplay__' in col]
```

The sample season is finished, so it has no fixtures of its own. `extract_fixtures_data` still returns the same columns,
which is the point. What training and fixtures share is their shape, never their contents.

Ask for a later moment on purpose and it says no.

```python exec="1" source="block" result="text" session="betting-moment"
import pandas as pd
try:
    DataLoader(
        param_grid={'league': ['England']},
        stats=SampleSoccerStatsSource(),
        odds=SampleSoccerOddsSource(),
        odds_type='market_average',
        input_event_status='inplay',
        input_event_time=pd.Timedelta('45min'),
    ).extract_train_data()
except ValueError as error:
    print(error)
```

That is not pedantry. A model shown the score at half time and asked to bet at the price offered before the match
backtests at a return no bettor could ever have had.

The rest is ordinary scikit-learn.

```python exec="1" source="block" result="text" session="betting-moment"
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sportsbet.evaluation import ClassifierBettor, backtest

num = X_train.columns[X_train.dtypes == float]   # numeric features for the classifier

bettor = ClassifierBettor(classifier=make_pipeline(SimpleImputer(), KNeighborsClassifier(3)))
backtest(bettor, X_train[num], Y_train, O_train)          # evaluate on history
bettor.fit(X_train[num], Y_train)
```

Point the fitted bettor at the fixtures of a live source and it returns the value bets of the matches that have not been
played. See [doing this on real data](#doing-this-on-real-data).

## Betting in-play

Once a match is live, the snapshots up to the current minute exist, so a model may use the in play features up to that
minute, but not beyond it. To bet at half time, train on the features up to 45 minutes and serve on the live state of
the match.

This needs odds that were quoted in play, and no free feed has them, because nobody recorded what the price was at
minute 45. The sample above cannot do it, and neither can football-data. A source with time stamped prices can, and
[`OddsApiOddsSource`][sportsbet.sources.OddsApiOddsSource] is one, a paid one.

To show the mechanism without buying anything, here are two sources of their own snapshots, with a price quoted at half
time.

```python exec="1" source="block" result="text" session="betting-moment"
import pandas as pd
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import BaseOddsSource, BaseStatsSource, Item

MATCHES = [('2024-08-16', 'Arsenal', 'Chelsea', 2, 0), ('2024-08-23', 'Everton', 'Spurs', 1, 2)]
SEASON = Item(url='file:///live', params={'league': 'England', 'division': 1, 'year': 2025})


def build_snapshots():
    """Two matches, each priced before kick-off and again at half time."""
    stats, odds = [], []
    for date, home, away, home_goals, away_goals in MATCHES:
        kickoff = pd.Timestamp(date, tz='UTC')
        identity = dict(date=kickoff, league='England', division=1, year=2025, home_team=home, away_team=away)
        stats += [
            dict(**identity, event_status='preplay', event_time=0, home_league_points_avg=2.1),
            dict(**identity, event_status='inplay', event_time=45, home_league_points_avg=2.1, home_goals=1),
            dict(**identity, event_status='postplay', event_time=0, home_league_points_avg=2.1, home_goals=home_goals,
                 home_score=home_goals, away_score=away_goals,
                 home_score_regulation=home_goals, away_score_regulation=away_goals),
        ]
        for status, minutes, price in (('preplay', 0, 1.7), ('inplay', 45, 2.4)):
            odds.append(dict(**identity, event_status=status, event_time=minutes,
                             provider='live', moneyline_home_regulation=price, moneyline_draw_regulation=3.6,
                             moneyline_away_regulation=4.8))
    return pd.DataFrame(stats), pd.DataFrame(odds)


class LiveStatsSource(BaseStatsSource):
    name, sport = 'live', 'soccer'

    def _get_items(self, param_grid):
        return [SEASON]

    def _get_data(self, items):
        return build_snapshots()[0] if items else pd.DataFrame()


class LiveOddsSource(BaseOddsSource):
    name, sport, default_odds_type = 'live', None, 'live'

    def _get_items(self, param_grid):
        return [SEASON]

    def _get_data(self, items):
        return build_snapshots()[1] if items else pd.DataFrame()


dataloader = DataLoader(
    stats=LiveStatsSource(),
    odds=LiveOddsSource(),
    odds_type='live',
    input_event_status='inplay',
    input_event_time=pd.Timedelta('45min'),
)
X, Y, O = dataloader.extract_train_data()

# Buy a price at half time and the half-time score is yours to use.
assert [col for col in X.columns if '__inplay__45min' in col]
```

The score has to be carried at more than one moment for it to be a moment varying feature, here at half time and again
at the whistle. A column that appears at one moment only is time invariant, and it keeps its bare name.

The rule has not changed. A bet may use whatever was known when its price was quoted, and nothing later. Pre match odds
cap the features at kick off, half time odds cap them at half time.

## Doing this on real data

The sample above is a real season, but a frozen one, and it never grows a new fixture. A live feed does, and the flow is
identical. The only difference is that its data comes over the network.

```python exec="1" source="block" result="text" session="betting-moment"
from sportsbet.dataloaders import DataLoader
from sportsbet.sources import FootballDataOddsSource, FootballDataStatsSource

dataloader = DataLoader(
    param_grid={'league': ['England'], 'division': [1], 'year': [2025]},
    stats=FootballDataStatsSource(),
    odds=FootballDataOddsSource(),
    odds_type='market_average',
)
X_train, Y_train, O_train = dataloader.extract_train_data()
X_fix, _, O_fix = dataloader.extract_fixtures_data()
```

Extracting is what reaches the network. `extract_train_data` downloads the selected seasons, and
`extract_fixtures_data` downloads the current season of each selected league to build the upcoming matches. Run the
fixtures extraction again before each betting session to refresh them. Everything else on this page, the input horizon,
the training and serving symmetry, the backtest, is unchanged. See
[Downloading the data](../overview/user_guide/dataloader.md#downloading-the-data).

Each extraction downloads afresh and overwrites what the dataloader held, so if the upstream feed corrects a finished
season, extract again to pick it up. There is no cache to invalidate.

One honest limitation. The free feed carries pre match closing odds, so the in play flow above trains and predicts
correctly but cannot be backtested against a real in play price, because nobody recorded what the odds were at minute
45. To backtest an in play bet you need a source with time stamped prices, injected as the dataloader's
[odds source](../overview/user_guide/dataloader.md#sources).
