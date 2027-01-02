## MODIFIED Requirements

### Requirement: FootballOddsAPI identity and settings

`FootballOddsApiOddsSource(key_env, bookmakers=None, markets=None, opening=False, request_interval=0.1)` SHALL be an odds
source with the name `football_odds_api`, the sport `soccer` and the default odds type `betby`. It MUST keep its
arguments as attributes of the same names. `bookmakers` defaults to `['betby']`, and `markets` to `['1x2', 'ah', 'ou']`.

#### Scenario: Identity

- **WHEN** a user reads `name`, `sport` and `default_odds_type` of `FootballOddsApiOddsSource`
- **THEN** they are `football_odds_api`, `soccer` and `betby`

### Requirement: Priced matches

`get_data` SHALL ask `/history` once for each match of the item's season and each of the `bookmakers` that the vendor
lists for the match. With the key `demo`, it MUST leave out the matches that kicked off more than 6 days ago, which that
key cannot read.

#### Scenario: Bookmaker without the match

- **GIVEN** the bookmakers `bet365` and `kambi`
- **WHEN** the vendor lists a match with the feeds `kambi` and `betsson`
- **THEN** one request is made, for `kambi`
