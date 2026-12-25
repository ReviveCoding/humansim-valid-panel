# Updating survey forecasts as fieldwork progresses

Technical report · humansim-valid-panel

The 2024 ANES item V242036 asks about contact with a federal elected official or staff in the previous year. The development study asks whether fresh answers improve forecasts for new recruits relative to an update based on prior panel responses.

## Issuance before scoring

Calibration and evaluation have distinct roles. Each probability is locked before joining the evaluation answer. The retrospective workflow uses interview completion date as a proxy for availability. A delay between completion and actual access could change what a live forecaster knows.

Of 1,931 forecasts issued across 105 dates, 1,930 had a valid answer. The 904 early and 1,026 late answers included 201 positives overall. Use V240103b weights for the Brier score $B=\sum_i w_i(p_i-y_i)^2/\sum_i w_i$. Population rate error instead takes the absolute value after aggregating signed residuals. Errors that cancel in the rate can still increase Brier loss.

## Development result

| Update | Weighted Brier |
| --- | ---: |
| F0, previous-day panel | 0.08163327 |
| E6, roster-balanced panel | 0.08136753 |
| F1, mode conditional | 0.08145365 |
| F3, direct fresh sample | 0.08209045 |

F3 minus F0 was +0.00045718 (95% interval −0.00229770 to +0.00321205). Against F1 the difference was +0.00063680 (−0.00202491 to +0.00329850). Each comparison used 2,210 paired primary sampling unit deletions. Deleting the same unit from both methods preserves shared design variation.

## Earlier multi-item comparison

The historical HumanSim-Valid study used 968 development respondents and ten items. Against the training-share offset, temperature-scaled boosting reduced macro half-Brier from 0.242159 to 0.241106 and macro total variation from 0.043104 to 0.028166. These correspond to relative reductions of 0.43% and 34.7%. The larger aggregate improvement illustrates how a distribution can move closer to the target with little change in individual loss. The item set, outcome space and cohort differ from the contact experiment above, so their absolute scores cannot be ranked together.

## Decision and replication

The four-block development rule retained F0 despite E6's lower pooled score. Reconcile issue counts and weights in the ANES record before replaying the historical kit. For an independent test, freeze the sampling frame and record when each answer becomes available. The development table cannot establish improvement in both individual forecasts and population rates on a new survey.

## Source record

- [Project documentation at e1c2771e5](https://github.com/ReviveCoding/humansim-valid-panel/blob/e1c2771e5f35ed247a11246cd371ecaa7b4ef35c/README.md)
- [results/anes-contact.json](https://github.com/ReviveCoding/humansim-valid-panel/blob/e1c2771e5f35ed247a11246cd371ecaa7b4ef35c/results/anes-contact.json)
- [E6_PROTOCOL.md](https://github.com/ReviveCoding/humansim-valid-panel/blob/e1c2771e5f35ed247a11246cd371ecaa7b4ef35c/E6_PROTOCOL.md)
- [tools/preexperiment/contact_inference.py](https://github.com/ReviveCoding/humansim-valid-panel/blob/e1c2771e5f35ed247a11246cd371ecaa7b4ef35c/tools/preexperiment/contact_inference.py)
- [docs/study-guide.md](https://github.com/ReviveCoding/humansim-valid-panel/blob/e1c2771e5f35ed247a11246cd371ecaa7b4ef35c/docs/study-guide.md)
