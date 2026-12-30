# HumanSim Valid Panel

HumanSim Valid Panel forecasts individual survey answers and estimates population response rates as interviews arrive. The principal study uses the 2024 American National Election Studies (ANES) question on reported contact with a federal elected official or their staff in the previous 12 months (V242036).

The fieldwork pipeline assigns distinct calibration and evaluation roles, issues probabilities using information available by the issue date, verifies those probabilities, and joins evaluation answers after the forecast is locked. The evaluation compares survey-weighted Brier loss and population rate error. A stratified delete-one primary sampling unit (PSU) jackknife carries shared sampling variation through the paired comparison.

Across 1,931 development forecasts, E6 had the lowest pooled Brier score on the 1,930 valid answers. The prespecified four-block comparison retained the previous-day update (F0).

## Development evidence

The nonfinal new-recruit cohort had 1,931 issued forecasts over 105 dates. Of the 1,930 valid answers, 201 were positive. There were 904 valid early answers and 1,026 valid late answers.

| Method | Survey-weighted Brier |
| --- | ---: |
| Previous-day panel update (E4, F0) | 0.08163327 |
| Roster-balanced panel update for all recruits (E6) | 0.08136753 |
| Mode-conditional update (F1) | 0.08145365 |
| Direct fresh-sample calibration (F3) | 0.08209045 |

E6 had the lowest pooled Brier score (0.08136753). The [four-block development rule](TECHNICAL_REPORT.md) retained F0. Lower pooled error alone did not determine selection.

The F3 minus F0 Brier difference was +0.00045718 (95% interval −0.00229770 to +0.00321205). The F3 minus F1 difference was +0.00063680 (−0.00202491 to +0.00329850). Both comparisons used 2,210 paired PSU deletions. Independent survey fieldwork awaits a new sampling frame. The ANES development results use interview completion date as a proxy for availability.

[Aggregate results](results/anes-contact.json) · [E6 protocol](E6_PROTOCOL.md) · [Methods and historical experiments](docs/study-guide.md)

## Run the checks

Clone the repository into a Linux filesystem, such as the home directory of a WSL distribution. Run the following in the repository root. The checks use CPython 3.12.14 and the dependencies pinned for the historical study.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r release/G8_HumanSim/requirements.txt
bash tools/g8.sh verify
```

The same command runs in continuous integration. It checks the environment, exercises forecast and replay contracts, checks the published estimates and runs the survey CLI on a fabricated frame. The CLI checks assignment, late receipt, withdrawal, score denominators and the paired design variance against a hand calculation. The synthetic forecast suite blocks survey inputs and network calls. To keep the CLI command log for inspection, run `.venv/bin/python tests/run_survey_cli.py /path/to/new-directory` with an existing parent directory.

## Use the study workflows

```bash
bash tools/g8.sh --help
bash tools/g8.sh future plan
bash tools/g8.sh future prepare-anes --help
bash tools/g8.sh future infer --help
bash tools/g8.sh future survey --help
```

## Replay the historical study

The tagged source contains the study code, tests, source catalog and aggregate findings. A custodian supplies the historical archives for local replay.

| Local path from the repository root | Contents and use |
| --- | --- |
| `release/G8_HumanSim_Reproduction_Kit.zip` | Original reference kit. Its SHA-256 is `bbe06edd20d2433c864b11ce50cfd283932fae7c35adabbbe822226cb32118d5`. |
| `release/G8_HumanSim/parent/` and `release/G8_HumanSim/evidence/` | Copy these two directories from the original kit. Keep the tagged scripts and source catalog in place. |
| `inputs/` | The eight ANES and GSS archives listed in the source catalog. |
| `inputs/G8_E5_frozen_forecasts.zip` and `inputs/g8_public_classical_projection.zip` | Two additional inputs for restoring forecasts from the archived E5 run. |

With these assets, `bash tools/g8.sh restore` reconstructs and verifies an E5 work directory. Use `bash tools/g8.sh status` to inspect the resulting receipts. To reconstruct E1 through E5 from the source archives, use `bash tools/g8.sh baseline`. The SHA-256 inventory inside the original kit applies to that archive. For the tagged source ZIP, use the checksum attached to its GitHub release.

New issue and selection records bind to the implementation and numerical environment that produced them. The published development findings remain retrospective. A new independent field study requires its own sampling frame and participant-exclusion record.

[Source catalog](release/G8_HumanSim/sources.json) · [Historical replay record](release/G8_HumanSim/verified_replay.json)

## Technical report

[PDF, 8 pages](TECHNICAL_REPORT.pdf) · [LaTeX source](TECHNICAL_REPORT.tex) · [Short report](TECHNICAL_REPORT.md)
