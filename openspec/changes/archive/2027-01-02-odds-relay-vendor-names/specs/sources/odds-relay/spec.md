## MODIFIED Requirements

### Requirement: OddsRelay markets

`get_data` SHALL return one row per match and provider at `preplay` 0, with `date` as the kick-off in UTC. `h2h` SHALL
become the `moneyline` of `regulation` and `over_under` its `total` at 2.5 goals. The lay prices of an exchange SHALL be
rows of the provider `<exchange>_lay`. An outcome SHALL take the side of the team its name is closest to, and a market
whose names fit neither team MUST be left out. A match listed twice under the same names SHALL keep one row per
provider.

#### Scenario: Back and lay prices apart

- **WHEN** `betfair_exchange` prices the home side at 1.8 to back and 1.82 to lay
- **THEN** the rows of `betfair_exchange` and `betfair_exchange_lay` have `moneyline_home_regulation` 1.8 and 1.82

#### Scenario: A bookmaker's own names

- **WHEN** a bookmaker prices `Man Utd`, `Draw` and `Man City` for Manchester City against Manchester United
- **THEN** the price of `Man City` is `moneyline_home_regulation`

## REMOVED Requirements

### Requirement: Club names

**Reason**: `resolve_odds` pairs team names through their fixtures, for every source (#205).

**Migration**: None. The dataloader pairs the vendor's spellings with the statistics, and an alias covers a club that
neither its spelling nor its fixtures place.
