# Delta for evaluation/bettors

## REMOVED Requirements

### Requirement: Build a bettor from text
**Reason**: The builder moves to the MCP server, its only caller.
**Migration**: Import it from `sportsbet.mcp`; see the same requirement in `interfaces/mcp-server`.

### Requirement: Staking strategies are in a model's scope
**Reason**: The builder moves to the MCP server, its only caller.
**Migration**: Import it from `sportsbet.mcp`; see the same requirement in `interfaces/mcp-server`.
