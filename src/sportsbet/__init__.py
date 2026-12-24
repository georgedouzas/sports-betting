"""Extract sports betting data, build predictive models, and find the value bets they back.

The library has five submodules:

- [`core`][sportsbet.core]: Share the identity columns, types, errors and helpers the other submodules use.
- [`sources`][sportsbet.sources]: Read match statistics and odds from data feeds.
- [`dataloaders`][sportsbet.dataloaders]: Shape the source data into modelling data.
- [`evaluation`][sportsbet.evaluation]: Build and evaluate betting models.
- [`mcp`][sportsbet.mcp]: Serve the library to agents as the `sportsbet-mcp` server, and build its objects from text.
"""
