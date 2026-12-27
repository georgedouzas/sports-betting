# Spec Delta

## MODIFIED Requirements

### Requirement: Selection of training seasons by param_grid
`param_grid` SHALL select the training seasons in the manner of scikit-learn's `ParameterGrid`. `None` SHALL select
every combination. A dictionary with keys among `league`, `division` and `year` SHALL keep the combinations whose
values are in its lists, and a missing key SHALL allow every value. A list of dictionaries SHALL keep the union. The
candidates SHALL be the combinations both sources publish. Another key MUST raise `ValueError` on extraction.

#### Scenario: Only the selected season is downloaded for training
- **GIVEN** a statistics source publishing England 2024 and England 2026
- **AND** a dataloader with `param_grid={'league': ['England'], 'division': [1], 'year': [2024]}`
- **WHEN** the user calls `extract_exploration_data()`
- **THEN** only the England 2024 training item is fetched

#### Scenario: A key outside the season keys
- **GIVEN** a dataloader with `param_grid={'leauge': ['England']}`
- **WHEN** the user calls `extract_exploration_data()`
- **THEN** Python raises `ValueError` naming `leauge` and the keys `league`, `division` and `year`
- **AND** nothing is downloaded
