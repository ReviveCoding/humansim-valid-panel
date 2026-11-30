# HumanSim Valid Panel

HumanSim Valid Panel forecasts individual survey answers and estimates population response rates as interviews arrive. The principal study uses the 2024 American National Election Studies (ANES) question on reported contact with a federal elected official or their staff in the previous 12 months (V242036).

The fieldwork pipeline assigns distinct calibration and evaluation roles, issues probabilities using information available by the issue date, verifies those probabilities, and joins evaluation answers after the forecast is locked. The evaluation compares survey-weighted Brier loss and population rate error. A stratified delete-one primary sampling unit (PSU) jackknife carries shared sampling variation through the paired comparison.

## Development evidence

The nonfinal new-recruit cohort had 1,931 issued forecasts over 105 dates. Of the 1,930 valid answers, 201 were positive. There were 904 valid early answers and 1,026 valid late answers.

| Method | Survey-weighted Brier |
| --- | ---: |
| Previous-day panel update (E4, F0) | 0.08163327 |
| Roster-balanced panel update for all recruits (E6) | 0.08136753 |
| Mode-conditional update (F1) | 0.08145365 |
| Direct fresh-sample calibration (F3) | 0.08209045 |

The F3 minus F0 Brier difference was +0.00045718 (95% interval −0.00229770 to +0.00321205). The F3 minus F1 difference was +0.00063680 (−0.00202491 to +0.00329850). Both comparisons used 2,210 paired PSU deletions. The four-block development rule retained F0. Independent survey fieldwork awaits a new sampling frame. The ANES development results use interview completion date as a proxy for availability.

[Aggregate results](results/anes-contact.json) · [E6 protocol](E6_PROTOCOL.md) · [Methods and historical experiments](docs/study-guide.md)

## Run the checks

Use a Linux checkout, or a checkout inside a WSL Linux filesystem. The historical numerical environment uses CPython 3.12.14.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r release/G8_HumanSim/requirements.txt
bash tools/g8.sh future preflight
bash tools/g8.sh future verify-synthetic
python -m unittest discover -s tests -p test_verified_fixes.py
run_dir=$(mktemp -d)
python tests/run_survey_cli.py "$run_dir/fieldwork"
```

The synthetic suite rejects access to survey inputs and network calls. The separate CLI exercise uses a fabricated frame to check assignment, issuance, late receipt, withdrawal, score denominators and the paired design variance against a hand calculation. It writes a command log and an aggregate result in the directory supplied.

## Use the study workflows

```bash
bash tools/g8.sh future plan
bash tools/g8.sh future prepare-anes --help
bash tools/g8.sh future infer --help
bash tools/g8.sh future survey --help
```

The repository includes study code, tests, a source catalog and aggregate findings. Respondent data, sealed outcomes and original evidence archives stay with their custodians. Historical replay also requires the checksum-identified reference kit, its evidence and parent archives, the eight original survey archives and the applicable probability locks. Place the reference kit at `release/G8_HumanSim_Reproduction_Kit.zip`, its `parent/` and `evidence/` directories under `release/G8_HumanSim/`, and survey inputs under `inputs/`. The historical verifier checks the archive and input hashes before fitting. New issue and selection records bind to the implementation and numerical environment that produced them.

[Source catalog](release/G8_HumanSim/sources.json) · [Historical replay record](release/G8_HumanSim/verified_replay.json)
