## ADDED Requirements

### Requirement: Football-data markets only where they are priced

The odds of a season SHALL carry a market column only when some match of the season prices it, and a line column only
when it carries a market the line settles.

#### Scenario: A season priced on the moneyline alone

- **GIVEN** a season file with moneyline prices and no total or spread prices
- **WHEN** the odds source gets the data of the season
- **THEN** the odds carry the three moneyline markets and no total or spread market or line column
