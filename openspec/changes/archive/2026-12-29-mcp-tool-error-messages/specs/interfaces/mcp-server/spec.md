## MODIFIED Requirements

### Requirement: Error reporting
A tool that raises SHALL fail with a tool error whose message is `Error executing tool <name>: <message>`, where the
message is the one the library raised, and a client SHALL receive that message as the text of the error result.
Arguments that do not match the input schema, such as a missing `stats`, SHALL fail with a tool error that names the
invalid argument.

#### Scenario: A model that does not exist
- **WHEN** a client calls `backtest` with `model='wishful'` on a saved dataloader
- **THEN** the call fails with a message that says `wishful` is not a model and shows how to write one

#### Scenario: A client receives the reason
- **GIVEN** a client connected to `sportsbet-mcp` over standard input and output
- **WHEN** it calls `available_params` with `stats='unknown'`
- **THEN** the result is an error whose text is `Error executing tool available_params:` followed by the message that
  names the available statistics sources
