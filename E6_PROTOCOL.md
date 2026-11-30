# G8 HumanSim E6 development protocol

## Primary scientific question

Among new 2024 ANES recruits, does reweighting the prior-day panel calibration stream toward the known pre-election roster improve forecasts of reported contact with a federal elected official or their staff over the preceding 12 months? The primary comparison changes the calibration weights alone. E4 supplies the reference forecasts and the update rule.

## Inputs and issue time

Use the eight public files pinned by the G8 release, its historical fits and the E5 common contact assessment. Keep the 400 fresh calibration-role recruits out of the assessment. The frozen common cohort has 1,931 forecasts, 1,930 valid outcomes and 201 positive responses. The outcome is V242036. The previous-day rule requires completion strictly before the issue date. Public interview dates reconstruct availability. No operational logs link completion, ingestion and publication.

Build the reference roster from all fresh recruits with a valid, strictly earlier pre-election completion date V243052. Use unit weights for these roster members. This includes pre-election respondents who never completed a post-election interview. It represents the available roster, with each member receiving equal mass. Use the final survey weights only for evaluation. The original final 661 respondents can contribute pre-election roster attributes. Their post-election outcomes are excluded from every read used for scoring.

## Locked comparison

1. Use the frozen E4 odds prediction on the identical ID, fold and issue date as the reference.
2. Compute three groups of indicators. The first group represents age under 35, 35 to 54, 55 to 64, 65 or older, and unknown using the original age code. The second represents the five pre-election interview mode codes V240002a and unknown. The third represents profile-only historical risk below 0.05, between 0.05 and 0.15, or at least 0.15. A risk of exactly 0.05 enters the middle group. Use the original E3 historical model A for roster risk and the fold-specific E5 profile-only A for each calibrator. Survey recruitment component and interview mode are separate fields.
3. For each issue day and target fold, calculate indicator means over the available pre-election roster. Reweight eligible earlier panel calibrators from their existing prior-wave design weights. Multiply each by exp(clip(x · beta, minus log 3, log 3)). Choose beta by minimizing the sum of squared differences from roster indicator means plus 0.01 times the sum of squared coefficients. Estimate coefficients on varying source columns only. Report remaining imbalance including unsupported categories. The cap, penalty and risk cutoffs are prespecified pilot choices.
4. Reuse the E4 empirical odds correction and its Kish-effective-size shrinkage with 20 pseudo-observations. Keep E4 for dates without eligible calibration observations or without an available roster. Save effective size, event counts, source size, roster size and covariate imbalance at each update.
5. Freeze IDs, E4, candidate probabilities, issue dates, code hash and protocol hash. Then join only allowed nonfinal outcomes. Report survey-weighted Brier, observed and predicted rates, signed error and absolute error for the full period, the published E5 early period and its complement. Positive signed error means overprediction. The point-estimate pilot writes no adoption decision.

## Subsequent tests

For uncertainty, repeat the E5 stratified delete-one-PSU procedure and refit the candidate weighting at every perturbation. Include the contribution of the estimated roster moments when the target of inference is the underlying population. Compare effects with the roster held fixed as a conditional sensitivity. Recompute both methods on the same assessment weights and retain dependence between calibration, roster and assessment. Report the 95% upper endpoint for both differences. The existing joint decision requires Brier below +0.005 and change in absolute rate error below 0 percentage points. A claim of better individual prediction also requires the Brier upper endpoint below zero.

A separate panel experiment adds within-person changes in pre-election political attention and campaign interest, plus past participation where available. Compare four conditions on common respondents and issue times: E4, source balancing, personal changes, and both. Compare prior-yes and prior-no groups separately. New recruits lack a linked prior answer. Evaluate the source-balancing comparison separately in those recruits.

The 2024 development outcomes have informed several analyses. For confirmation, retain a single prespecified primary contrast for a new survey cohort asking the same question. The locked parent final cohort and its nested 298 longitudinal cases require coordinated interpretation. A nested-panel result describes longitudinal panel participants.
