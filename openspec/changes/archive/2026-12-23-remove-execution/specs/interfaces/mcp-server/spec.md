# Spec Delta

## MODIFIED Requirements

### Requirement: Tool set
The server SHALL offer, in this order, `available_params`, `odds_types`, `extract_train_data`,
`extract_exploration_data`, `extract_fixtures_data`, `backtest`, `fit` and `bet`, and no other tool.

#### Scenario: Every tool is listed
- **WHEN** a client lists the tools
- **THEN** the names are exactly these eight, in this order

#### Scenario: No execution or browser tool
- **WHEN** a client lists the tools
- **THEN** no tool name starts with `execution_` or `browser_`

### Requirement: Tools are configured by their arguments
Every tool SHALL take everything it needs as arguments. No tool SHALL take a `config_path` or read a configuration file.
A tool that selects data SHALL take `stats`. Every other tool SHALL read saved data and take `dataloader`.

#### Scenario: The argument that locates the work
- **WHEN** a client reads the input schema of each tool
- **THEN** `available_params`, `odds_types`, `extract_train_data` and `extract_exploration_data` take `stats`
- **AND** `extract_fixtures_data`, `backtest`, `fit` and `bet` take `dataloader`

### Requirement: Secrets are never arguments
No tool SHALL take a key, password, secret, token, app key, username or credential as an argument. A data tool SHALL
name the environment variable that holds the odds key through `odds_key_env`.

#### Scenario: No tool takes a secret
- **WHEN** a client reads the input schema of every tool
- **THEN** no schema has a property named `key`, `password`, `secret`, `token`, `app_key`, `username` or `credential`
- **AND** every data selection tool has `odds_key_env`

### Requirement: Surface parity with the command line
Each command SHALL have a tool that accepts every option of the command, with `dataloader_path` as `dataloader`,
`bettor_path` as `bettor`, and `output` exempt. The pairs are `params`, `odds-types`, the three `extract` commands,
`backtest`, `fit` and `bet`.

#### Scenario: A command gains an option
- **WHEN** an option is added to `sportsbet evaluation backtest` and not to the `backtest` tool
- **THEN** the parity test fails and names the missing argument

#### Scenario: The command pairs
- **WHEN** the tools are listed
- **THEN** `available_params`, `odds_types`, `extract_train_data`, `extract_exploration_data`, `extract_fixtures_data`,
  `backtest`, `fit` and `bet` are present

## REMOVED Requirements

### Requirement: Execution tools
**Reason**: Placing bets is the caller's responsibility, so the server no longer talks to venues.
**Migration**: Call `bet` to get the value bets, and place them with your own code or another MCP server.

### Requirement: execution_run
**Reason**: Running an event at a venue is removed from the library.
**Migration**: Call `bet` to get the value bets, and schedule and place them yourself.

### Requirement: Browser tools
**Reason**: The browser tools existed to write browser venues, which the library no longer has.
**Migration**: Use a browser automation MCP server of your choice.

### Requirement: Browser session lifetime
**Reason**: The server no longer opens browser sessions.
**Migration**: None.

### Requirement: Venue kind matches the tool
**Reason**: No tool takes a venue any more.
**Migration**: None.

### Requirement: Execution extra
**Reason**: The `execution` extra is removed. Every tool needs only the `mcp` extra.
**Migration**: Install `sports-betting[mcp]` without the `execution` extra.
