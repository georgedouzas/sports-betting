# Spec Delta

## MODIFIED Requirements

### Requirement: Entry points
The library SHALL install a `sportsbet` console command, and `python -m sportsbet` SHALL run the same command. The top
group SHALL hold the command groups `dataloader` and `evaluation`, and no other group. Called with no command, it SHALL
print its help and exit with status 2. Called with `--help`, it SHALL print its help and exit with status 0.

#### Scenario: No command prints the help
- **WHEN** the user runs `sportsbet` with no arguments
- **THEN** the output contains `Create, test and use sports betting models.`
- **AND** the exit status is 2

#### Scenario: Help lists the groups
- **WHEN** the user runs `sportsbet --help`
- **THEN** the exit status is 0
- **AND** the output names the `dataloader` and `evaluation` groups

### Requirement: Commands are configured by their own options
Every command SHALL take everything it needs as command line options. No command SHALL read a configuration file. A
model or a dataloader that the user built in Python SHALL be passed as a file path or as a reference of the form
`file.py:NAME`.

#### Scenario: Discovery needs no file
- **WHEN** the user runs `sportsbet dataloader params --stats football-data --odds football-data --league England`
- **THEN** the exit status is 0
- **AND** the output lists `England`

### Requirement: Download once and reuse
Only `dataloader params`, `dataloader odds-types`, `dataloader train extract` and `dataloader exploration extract` SHALL
take the data selection. `dataloader fixtures extract` and the `evaluation` commands SHALL read a dataloader saved by
`dataloader train extract` through `--dataloader`, and `evaluation bet` SHALL read a model saved by `evaluation fit`
through `--bettor`.

#### Scenario: The evaluation commands read the saved file
- **WHEN** the user runs `evaluation backtest`, `evaluation fit` and `evaluation bet` after `dataloader train extract`
- **THEN** each command reads the saved dataloader and none of them takes `--stats`

## REMOVED Requirements

### Requirement: execution commands
**Reason**: Placing bets is the caller's responsibility, so the `execution` group is removed.
**Migration**: Run `sportsbet evaluation bet` to get the value bets, and place them with your own code.

### Requirement: execution outputs
**Reason**: The `execution` commands that produced these outputs are removed.
**Migration**: None. `sportsbet evaluation bet -o` still writes `value_bets.csv`.

### Requirement: execution page commands
**Reason**: Exploring a bookmaker's website was only needed to write a browser venue, which the library no longer has.
**Migration**: Use a browser automation tool of your choice directly.

### Requirement: Venue kind matches the command
**Reason**: No command takes a venue any more.
**Migration**: None.

### Requirement: Execution extra
**Reason**: The `execution` extra is removed, so no command needs an extra.
**Migration**: Install `sports-betting` without the `execution` extra. The `dataloader` and `evaluation` commands are
unchanged.

### Requirement: Execution parity
**Reason**: There is no execution capability left to mirror.
**Migration**: None.
