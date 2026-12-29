## MODIFIED Requirements

### Requirement: Server entry point
The library SHALL install a `sportsbet-mcp` console command that runs an MCP server named `sportsbet` over standard
input and output. The server SHALL require the `mcp` extra, installed with `pip install 'sports-betting[mcp]'`.
Without it, importing `sportsbet.mcp` SHALL raise `ImportError` naming that command. The Python module `sportsbet.mcp`
SHALL expose the server as `server` and the command as `run`.

#### Scenario: The server lists its tools
- **GIVEN** the `mcp` extra is installed
- **WHEN** a client lists the tools of `sportsbet.mcp.server`
- **THEN** it receives the tools of this capability

#### Scenario: The missing extra is named
- **GIVEN** the `mcp` package is not installed
- **WHEN** a caller imports `sportsbet.mcp`
- **THEN** an `ImportError` is raised whose message contains `pip install 'sports-betting[mcp]'`
