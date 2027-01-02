## MODIFIED Requirements

### Requirement: Key in a header

Every request SHALL carry the header `X-Api-Key` with the value of the environment variable named by `key_env`, read at
the moment of the request, and SHALL start at least `request_interval` seconds after the one before it. A `Retry-After`
of up to an hour SHALL be waited. No item MUST carry the key. A missing variable MUST raise `KeyError` naming it.

#### Scenario: Key never stored

- **GIVEN** the variable `FOOTBALL_ODDS_API_KEY` holds `secret-key`
- **WHEN** a caller gets the items of England division 1 and their data
- **THEN** each request carries `X-Api-Key: secret-key`, and no item URL holds `secret-key`
