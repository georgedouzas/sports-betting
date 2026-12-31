# Proposal

## Why

A backtest reports yield, ROI, drawdown and Sharpe ratio, and all of them need hundreds of bets before they separate
skill from luck. Closing line value, how much better the price a bettor took is than the margin-free closing price,
settles that question with far fewer bets, and the library has no way to measure it (#198). football-data already
publishes closing prices for its recent seasons, and the source throws them away except to fill gaps.

## What Changes

- `backtest` takes the keyword `closing_odds=None`, odds data in the shape of `O` holding the closing prices of the
  same matches. With it, the results gain `Number of bets with closing price` and `CLV percentage`, the mean over those
  bets of 100 times the bet's odds times the margin-free closing probability, minus one hundred.
- A bet counts only where the closing data prices its whole complementary group. Bets on line markets are left out,
  since `O` carries no line and a closing price at another line is not the same bet.
- `FootballDataOddsSource` takes `closing=False`. With `closing=True` its snapshots carry the closing prices, under the
  same providers and markets, and a price the feed does not record as closing is missing. With `closing=False` the
  snapshots are unchanged.
- The `backtest` tool takes `closing_dataloader`, the path of a second saved extraction whose `O` holds the closing
  prices, and `extract_train_data` takes `odds_closing`, passed to the football-data odds source.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `evaluation/backtesting`: the backtest takes closing odds and reports closing line value.
- `sources/football-data`: the odds source can carry the closing prices instead of the earlier ones.
- `interfaces/mcp-server`: `backtest` reads closing odds from a second saved extraction, and `extract_train_data` asks
  football-data for its closing prices.

## Impact

- `src/sportsbet/evaluation/_backtest.py`, `src/sportsbet/sources/_odds/_football_data.py`,
  `src/sportsbet/sources/_common/_football_data.py`, `src/sportsbet/mcp/_builders.py`, `src/sportsbet/mcp/_server.py`
  and the tests of each, with the parity test of `tests/mcp/test_server.py`.
- `docs/overview/user_guide/bettor.md` (Backtesting) and `docs/overview/user_guide/sources.md`.
- No new dependency.
