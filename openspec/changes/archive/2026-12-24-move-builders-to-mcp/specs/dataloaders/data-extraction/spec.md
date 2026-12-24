# Delta for dataloaders/data-extraction

## REMOVED Requirements

### Requirement: Build a dataloader from source names
**Reason**: The builder moves to the MCP server, its only caller.
**Migration**: Import it from `sportsbet.mcp`; see the same requirement in `interfaces/mcp-server`.

### Requirement: Build errors
**Reason**: The builder moves to the MCP server, its only caller.
**Migration**: Import it from `sportsbet.mcp`; see the same requirement in `interfaces/mcp-server`.

### Requirement: Build extraction settings from text
**Reason**: The builder moves to the MCP server, its only caller.
**Migration**: Import it from `sportsbet.mcp`; see the same requirement in `interfaces/mcp-server`.
