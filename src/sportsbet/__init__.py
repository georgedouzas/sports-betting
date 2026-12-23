"""Extract sports betting data, build predictive models, and find the value bets they back.

The library has three submodules:

- [`sources`][sportsbet.sources]: Read match statistics and odds from data feeds.
- [`dataloaders`][sportsbet.dataloaders]: Shape the source data into modelling data.
- [`evaluation`][sportsbet.evaluation]: Build and evaluate betting models.

The same capabilities are reached from the `sportsbet` command line and from the `sportsbet-mcp` server.
"""
