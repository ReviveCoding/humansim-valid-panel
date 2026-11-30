# G8 HumanSim

## Reproducing individual survey forecasts and population response rates

Audited English edition • 26 November 2026 • G8 experiments E1 through E5 and the diagnostics between E3 and E4

G8 HumanSim asks whether knowing a respondent’s own earlier answer improves a forecast of their next answer, and whether answers from other respondents who have already finished their interviews improve a population estimate. Its primary outcome is reported contact with a federal elected official or their staff in the previous 12 months. The secondary outcomes are protest participation and petition signing. An individual forecast is the probability of answering yes. A population forecast is the survey-weighted mean of those probabilities. Administrative records of the underlying actions were unavailable.

On 421 panel development respondents and 499 historical respondents, adding personal history reduced individual Brier loss by 7.04% and 7.20%, respectively. It increased the absolute error in the estimated response rate in both groups. On a common assessment set of 1,930 fresh recruits, a rolling update based on earlier panel responses produced an absolute rate error of 0.146 percentage points (pp). Switching the calibration source to fresh recruits lowered Brier from 0.081633 to 0.081563 and increased rate error to 1.973 pp. None of the 16 E5 comparisons met both statistical criteria when calibration and assessment sampling variation were included.

The existing research decision is to retain the history blend B for forecasts issued before the post-election interview and carry both E3 and panel-calibrated E4 forward for contact forecasts during fieldwork. The 2024 development and re-evaluation groups were examined repeatedly. The original 661-person final cohort includes 298 longitudinal panelists with frozen G8 forecasts. Their current responses have not been scored. There is no linked production record of interview completion, system receipt and forecast issuance.

| Experiment | What changes | What the evidence resolves |
|---|---|---|
| E1 | Add one person’s own answer from four years earlier | Better individual point estimates in two cohorts. The aggregate-rate errors grew. |
| E2 | Fit a fixed log-odds intercept on a separate 2024 calibration group | The added intercept on the history blend changed rate error by about 0.0004 pp. Only one cohort passed the rate criterion. |
| E3 | Train on 2016 history and 2020 responses, then predict 2024 using person-disjoint fits | The conditional history model’s advantage over a transition rate in development did not recur in the re-evaluation group. |
| E4 | Update the log odds with other respondents’ outcomes available by issue time | E4 improved both contact point estimates in three ANES cohorts. Sampling uncertainty prevented adoption under the joint gate. |
| E5 | Vary the calibration source, transition structure, item and reporting delay | The choice with the lowest individual loss differed from the choice with the smallest rate error. Delay reduced the number receiving an update. |

## 1. Historical replay from the reference kit

Obtain the checksum-identified historical reference kit `G8_HumanSim_Reproduction_Kit.zip` from the study custodian and run the following from its containing directory. The tested platform is x86-64 Linux with CPython 3.12.14 and glibc 2.41. The commands also describe a Linux environment under WSL2. The release requires a CPU, Python with venv, curl, unzip and sha256sum. Allow at least 2 GB of free space for inputs, intermediate data and the Python environment.

```bash
unzip -q G8_HumanSim_Reproduction_Kit.zip
cd G8_HumanSim
sha256sum -c SHA256SUMS.txt
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --stage all --baseline public --inputs ../g8_inputs --work ../g8_run
```

Success produces `PASS E1, E2, E3, E3-E4, E4, E5` and writes `../g8_run/verification.json`. Reuse the input directory to save downloads. Choose a new or empty work directory on every run, outside the input directory for the layout shown. The runner fixes BLAS and OpenMP thread counts at one. Run Python with assertions enabled. The reference numerical environment uses NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 and threadpoolctl 3.6.0. The fresh audit environment used OpenBLAS 0.3.30. The requirements file also pins the five transitive packages installed in that environment. Exact floating-point fingerprints can depend on libraries and hardware.

| Command option | Purpose and dependency |
|---|---|
| `--stage extract --work ../g8_reference` | Unpack and verify the published scripts, protocols, historical reports and aggregate reference tables. Requires no survey downloads or numerical packages. |
| `--stage e1-e3` | Rebuild historical models, issue predictions, score nonfinal cohorts, and run independent reconstructions. |
| `--stage bridge` | Reproduce three-item diagnostics, clock sensitivities, and tests that change later calibration answers. |
| `--stage e4` | Rebuild the ANES and GSS forecasts, local receipt replay and joint survey-design comparisons. |
| `--stage e5` | Rebuild the calibration-source, transition and delay experiments. The standalone stage reads the published E4 locks and reference metrics as upstream inputs. The all-stage run first regenerates those E4 inputs. |
| `--baseline public` | Default. Fetch the pinned survey releases and fit the classical parent model from public data. The two required parent code packages are in the kit. |
| `--baseline archive` | Use the optional original parent cache named in Section 2. Supply that ZIP in the inputs directory. The same scientific reference values are checked. |

The default run verifies eight public ZIPs by SHA-256 and caches an additional file, `g8_public_classical_projection.zip`. To force a new fit, give the runner an input directory containing only the eight official files, or let it download them into a new directory. To replay offline, place the archived releases under the exact names shown below and install the pinned Python dependencies beforehand. Newly computed respondent-level files remain in the private working directory. The release contains project code, protocols and aggregate evidence.

### How the public baseline is reconstructed

The G8 baseline requires 19 classical probability arrays from the parent study. The public path identifies the 661 final respondents using pre-election and administrative fields, excludes them, and selects target values only for nonfinal row offsets. It reconstructs training, calibration and development probabilities for all ten parent items, the five outer training folds, four inner folds per outer fold, and two further partitions for inner calibration. The archived code supplies the model, temperature and intercept fitting functions. Each NPY array must match an independently recorded historical SHA-256. The public refit exits before E1 starts, releasing its model-fitting memory.

The rebuilt ZIP contains just the fields consumed by G8. Its fixed SHA-256 is `2ad89133128228496c80919b85dcdb3ea21080c31dbe62a4df7240b1964a036d`. The runner changes two input-provenance references in the working copy and recalculates its affected input manifests. It logs the before-and-after code hashes in `run/public-input-adapter.json`. Historical model coefficients, reference forecasts, scores and their hashes stay in `reference/`. The original and projected container hashes are both listed in `public_baseline_lock.json`.

For an independent check using the earlier E5 entry point, supply the three original HumanSim archives and the three core ANES inputs to `original_inputs/`, then run the commands below from the extracted kit directory. Compare the generated `aggregate/scores.csv` and `aggregate/joint_contrasts.csv` against the checksums in Section 8. The archived evidence includes the original-language reports. Their substantive findings and operational instructions are given here in English.

```bash
unzip -q evidence/G8_HumanSim_E5_Evidence.zip -d ../published_e5
python ../published_e5/replay.py --inputs ../original_inputs --work ../original_e5_run
```

## 2. Source data and version identity

Use the 19 May 2026 releases of the 2024 ANES Time Series and the three-wave merged panel. The question-timing file is dated 21 November 2025. For the 2020 joint sample use the 8 April 2022 Stata release. The single-year GSS archive URLs can serve later revisions. A different checksum requires locating the pinned copy before conducting an exact replay. The publisher pages provide the questionnaires, sampling documentation, crosswalk and release history. [ANES 2024 Time Series](https://electionstudies.org/data-center/2024-time-series-study/) · [ANES three-wave panel](https://electionstudies.org/data-center/2016-2020-2024-panel-merged-study/) · [ANES–GSS Joint Study](https://electionstudies.org/data-center/anes-gss-2020-joint-study/) · [NORC GSS Stata files](https://gss.norc.org/us/en/gss/get-the-data/stata.html)

| File or download | Use | Expected SHA-256 |
| --- | --- | --- |
| [official_2024_stata.zip](https://electionstudies.org/anes_timeseries_2024_stata_20260519/) | 2024 respondent frame, predictors, outcomes, clocks and survey design | `5d5cd73913d167e376f8bdd0d2198cb678016ee7b20b92fb85525b0f575aea8b` |
| [official_panel.zip](https://electionstudies.org/anes_mergedfile_2016-2020-2024panel_csv_20260519/) | Three-wave panel IDs, history, source outcomes and design | `fa935f061fa8e4265c748ca56e5f83fbbfbfd7aa25ffac0a4bf11aa5cfef31ee` |
| [official_crosswalk.zip](https://electionstudies.org/repeated_variables_2016_20_24/) | Official repeated-item crosswalk | `9a54fad3717387fec9aadc79735135904558d5aa04326870dadbe8d210b9a47e` |
| [question_timings.zip](https://electionstudies.org/anes_timeseries_2024_questiontimings_csv_20251121/) | Question-duration diagnostics | `f9c63e9de87a6dc678584c38f4dcde380981370d7b09b88451c5e3cac0ecec33` |
| [anes_gss_2020.zip](https://electionstudies.org/anes_timeseries_2020_gss_stata_20220408/) | ANES outcomes and design in the 2020 joint study | `13c7e3f517957b40cfbb6a9b35c68e0ed56a16b747d94396fb8ea0f740273fc7` |
| [gss_panel20.zip](https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/GSS_2020_panel_stata_1a.zip) | Earlier GSS profiles for joint-study respondents | `d1ae45c793a4fc3f8bbf4af65b11762c8d814106cecd11f244a2831d2272dc6d` |
| [gss2014.zip](https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2014_stata.zip) | Training cohort for the external three-predictor model | `46b7e9897f65ab7d8d6120f40f2eca8954c9e6f32b4421f65e181f34da0aaedc` |
| [gss2024.zip](https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/2024_stata.zip) | External cross-section and item responses | `107c11ce811c004207844bd2d23265ec32370e27b72d965c630fe849fc971b6f` |
| `HumanSim_Valid_Methods_Implementation_and_Results.zip` | Optional third parent archive for --baseline archive | `f8e837b4cc60f2b8159e949ed7ebf41c6a862068eb21fcfd02130b75a2002ae3` |
| `HumanSim_Valid_v1_2_CPU_First_Evidence.zip` | Parent model, calibration and harmonization code. Bundled | `58c6ab5e5ef6a6a6c5f762afa41b4c8349896d7f82fd6efce1328bead722c3c7` |
| `HumanSim_Valid_Experiment_Package.zip` | Parent specification and selection results. Bundled | `d8ca9d0f943bc2520d7e56ceafa82714535611b3d93b8ea3a3251edc852f5f2d` |

### Respondents, keys and split rules

| Population | Count | Construction and role |
|---|---|---|
| 2024 ANES public file | 5,521 pre-election, 4,964 post-election | Both interviews, eligible component and mode, and a positive analysis weight leave 4,764 people. |
| Parent study | 2,437 train, 968 development, 698 calibration, 661 final | Each person has one role for all items. Development was used to select the parent baseline. |
| Longitudinal history | 2,839 original 2016 panelists, 2,670 eligible 2020 completers | E3 through E5 fit on 2020 records without conditioning on return in 2024. Of these, 2,171 have a 2024 ID and 101 completed only the 2024 pre-election interview. |
| E1 and E2 historical comparison | 499 | Completed 2020, had a positive panel weight and no 2024 ID. Valid 2016 history for 498. One person falls back to baseline. This is backward transfer of a model fitted in 2024. |
| Eligible 2024 longitudinal panel | 2,070 | 1,051 train-role re-evaluation, 423 development, 298 calibration, 298 final. The two groups of 298 are disjoint. Contact has 421 valid development outcomes. |
| New 2024 recruits in the three nonfinal roles | 2,331 | No linked personal 2020 answer. Valid assessments are 2,330 for contact, 2,328 for protest and 2,327 for petition. |
| E5 fresh common assessment | 1,931 issued, 1,930 valid for contact | Reserve the 400 fresh calibration-role respondents. Assess the identical fresh train and development recruits for every calibration-source comparison. There are 201 positive outcomes. |
| Parent’s separate 2020 cross-sectional transfer | 4,783 | Three harmonized items. This is a different sample from the 499 backward-transfer cases and the 2,670 forward-model training records. |
| E4 external calibration and assessment rosters | Joint 2020, 243 and 921. GSS 2024, 665 and 2,644 | Roster counts precede item-specific eligibility. The GSS questionnaire assignment and item nonresponse produce smaller scored denominators. |

Build the 2024 parent frame by filtering `V240002c == 2`, `V240003 in {1,2,3}`, `V240002b in {1,2,4,5}` and `V240108b > 0`, then sort by integer ID `V240001`. Sample component codes are 1 for the 2016–2020–2024 panel, 2 for fresh web recruitment and 3 for fresh face-to-face recruitment. Component 4 is the GSS sample. The allowed post-election response modes are face-to-face, web, telephone and video. Recruitment component and interview mode are distinct fields.

For each person encode the UTF-8 string `humansim_valid/v1.1|split|20261121|{component}|{case}`, with both placeholders written as unpadded decimal integers. Interpret the first eight SHA-256 bytes as an unsigned big-endian integer and divide by 2 to the 64th power. Assign train for [0, 0.50), development for [0.50, 0.70), calibration for [0.70, 0.85), and final otherwise. The linkage key in the parent cache is the first 24 hex digits of SHA-256 of `hsv-methods-v1|{case}`. Use one-to-one joins and verify the order of IDs, weights and outcomes after each join.

Link waves with original person ID `V160001_orig` and wave IDs `V200001` and `V240001`. The 2020 source selection is `V200004 == 3` and `V200011b > 0`. The split of 499 historical respondents uses the additional requirement of no positive 2024 case ID. Never use 2024 return as a training criterion for the forward model.

### Targets, predictors and survey design

| Outcome in the preceding 12 months | 2016 history | 2020 outcome or history | 2024 assessment |
|---|---|---|---|
| Contact with a federal elected official or their staff | V162198 | V202034 | V242036 |
| Joining a protest march, rally or demonstration | V162018a | V202025 | V242029 |
| Signing an online or paper petition | V162018b | V202026 | V242030 |

Code ANES 1 as yes (1) and 2 as no (0). Treat all other values as unavailable for binary scoring. A missing current answer leaves the issuance in the forecast count and removes it from that item’s score. A missing previous answer returns the profile-based probability. The two excluded raw contact values on the 2024 development panel were −9 and 5. The work-related contact exclusion is explicit for the 2024 and 2020 comparison, with the 2020 exclusion in the introduction. The 2016 item supplies the older history. [Official 2024 questionnaire](https://electionstudies.org/wp-content/uploads/2026/04/anes_timeseries_2024_questionnaire_accessible_html.html)

The parent uses the following five demographic variables and twenty pre-election responses. The cross-wave model retains the 23 predictors with a 2020 counterpart. Each row names a single feature. The earlier response to the outcome item enters through a separate adjustment.

| Profile variable | 2024 field | 2020 equivalent |
| --- | --- | --- |
| Age on election day | V241458x | V201507x |
| Marital status | V241461x | V201508 |
| Education, five categories | V241465x | V201511x |
| Self-reported gender | V241551 | Excluded |
| Household income, six groups | V241567x | Excluded |
| Attention to politics and elections | V241004 | V201005 |
| Interest in following campaigns | V241005 | V201006 |
| Direction of the country | V241117 | V201114 |
| Hope about the country | V241118 | V201115 |
| Fear about the country | V241119 | V201116 |
| Worry about the country | V241123 | V201120 |
| Liberal to conservative self-placement | V241177 | V201200 |
| Party identification | V241227x | V201231x |
| Trust in the federal government | V241229 | V201233 |
| Whose interests the government serves | V241231 | V201234 |
| Perceived waste of tax revenue | V241232 | V201235 |
| Perceived corruption in government | V241233 | V201236 |
| General trust in other people | V241234 | V201237 |
| Elections and government responsiveness | V241235 | V201238 |
| Spending and public services | V241239 | V201246 |
| Government versus private health insurance | V241245 | V201252 |
| Guaranteed jobs and income | V241252 | V201255 |
| Environmental protection and business | V241258 | V201262 |
| Economic outlook in the next 12 months | V241295 | V201328 |
| Worry about current personal finances | V241539 | V201594 |

In the parent model, encode category labels separately for each variable, preserve the distinctions among coded missing values and system missing, and bin age at 35, 55 and 65 for valid ages starting at 18. Fit the one-hot encoder on the fitting records. In the 23-feature model, use age categories for 18–34, 35–54, 55–64 and 65–80, with code 0 for other ages. Merge 2020 marital codes 1 and 2 into category 1 and reduce codes 3 through 6 by one. Map nonpositive or missing cross-wave category values to 0. Check remaining positive codes against the 2024 registered categories, including 1 through 7 on the four policy scales.

The ten parent post-election items determine the original multitask evaluation and baseline refit. For the five-level responses, code 1 is strongest agreement and 5 is strongest disagreement. For trust, 1 is the highest and 4 the lowest level. Parent probabilities retain the original category order. Protest and petition enter the later G8 experiments separately.

| 2024 parent target | Respondent-reported outcome or attitude | Coding |
| --- | --- | --- |
| V242034 | Attended a community or school issues meeting | 1 yes, 2 no |
| V242035 | Did volunteer work | 1 yes, 2 no |
| V242036 | Contacted a federal elected official or their staff | 1 yes, 2 no |
| V242037 | Bought or boycotted on social or political grounds | 1 yes, 2 no |
| V242409 | Preference for democracy | 1 to 5, agreement |
| V242410 | Courts can limit government overreach | 1 to 5, agreement |
| V242414 | Decisions by independent experts | 1 to 5, agreement |
| V242415 | Decisions by public referendum | 1 to 5, agreement |
| V242420 | Trust in scientists | 1 to 4, trust |
| V242422 | Trust in traditional news media | 1 to 4, trust |

| Application | Analysis weight, primary sampling unit and stratum, or recorded time |
|---|---|
| Parent, full 2024 sample | `V240108b/c/d`. The b field is the weight, c the primary sampling unit (PSU), and d the stratum. |
| 2024 longitudinal assessment | `V240106b/c/d`. E2 fits its fixed intercept with the 2024 panel weight. Rolling panel calibrations use the earlier wave’s `V200011b`. The 2020 panel assessment design is `V200011b/c/d`. |
| 2024 fresh assessment | Combined `V240103b/c/d`, fresh web `V240102b/c/d`, fresh in-person `V240101b/c/d`. Fresh calibration records have unit weight in the source comparison. |
| ANES clock | Pre-election end date `V243052`, post-election start date/time `V243060/061`, post-election end date/time `V243062/063`. The alternative clock uses `V243008`, the majority time zone in the respondent’s state. |
| External surveys | Joint 2020 `V200017b/c/d`, GSS 2024 `wtssps/vpsu/vstrat`. GSS 2014 fitting uses `wtssps`. |

## 3. Parent model and criteria for comparison

Fit each parent item separately on valid responses. Normalize its training weights to mean one. The registered grid comprised a weighted class prior, L2 logistic regression with C equal to 0.1, 1 or 10, and histogram gradient boosting with 7 or 15 maximum leaf nodes crossed with L2 penalty 1 or 10. The two feature sets contained either five demographics or all 25 fields. Selection took the lowest development macro half-Brier and broke ties within 0.000001 by total variation and then the registered order. The selected full model, `boost_7_10`, uses seven maximum leaves, L2 penalty 10, learning rate 0.05, 150 iterations, minimum 20 observations per leaf, no early stopping and seed 20261121. Unseen one-hot levels are ignored. Smooth the class prior by adding 0.5 per category. The prior also supplies a fallback when fewer than two classes occur in a fit.

Apply a common temperature to log probabilities and fit per-item class offsets. The temperature minimizes the mean of the ten weighted negative log likelihoods over [0.5, 3]. The deployed parent temperature was 1.2005318457. The training-share offset matches the weighted calibration-set mean of predictions to the smoothed class frequencies from training. The fold constructor sorts the first-eight-byte hash of `fold|{key}|{decimal case ID}` and assigns ranks modulo the number of folds. Keys are `outer`, `inner{f}` and `hsv-v12-inner-cal|{f}|{j}` in the nested training reconstruction. Deployment predictions use the full training fit. Training-side adjusted probabilities use held-person predictions.

On 968 development respondents, macro half-Brier changed from 0.242159 to 0.241106 and macro total variation from 0.043104 to 0.028166 for the temperature-scaled boost versus the training-share offset. This is a 0.43% relative reduction in individual loss and 34.7% in aggregate distribution error across ten items. A 50:50 probability mixture of the calibration-label and training-share offsets reduced total variation relative to boosting in each of three held recruitment domains. On the 4,783-person 2020 cross-section, the same fixed mixture produced mean total variation 0.036052 versus 0.034849 for the boost over three harmonized civic items.

### Metrics and sampling uncertainty

Within an item’s valid assessment records, let w sum to one, p be the predicted probability of yes and y the observed binary response.

| Quantity | Calculation or interpretation |
|---|---|
| Individual binary Brier | Sum of w × (p − y)². Parent multiclass half-Brier is half the sum of squared class errors averaged over respondents. It equals this expression for two classes. |
| Signed response-rate error | 100 × sum of w × (p − y), in pp. Positive values mean overprediction. |
| Absolute response-rate error | Magnitude of the signed error, in pp. Parent total variation (TV) is half the sum of absolute differences between predicted and observed class shares. Binary TV of 0.01 equals 1 pp. |
| Raw log loss and certain errors | Use the negative natural log of the issued probability of the outcome. A zero probability on an observed event gives infinite loss. In the E5 CSV this appears as an empty raw-log-loss cell together with a positive certain-error count. |
| Pairing | Compare candidate minus reference on exactly the same respondents, valid outcomes, issue times and assessment weights. Negative changes favor the candidate on either loss. |
| G8 joint decision | The 95% upper endpoint for ΔBrier must be below +0.005, and the conservative 95% upper endpoint for Δabsolute rate error must be below 0 pp. Individual superiority requires a Brier upper endpoint below zero. |
| Parent final routing gate | At the 25% budget the parent’s one-sided 97.5% upper bounds used < +0.005 half-Brier and < −0.010 TV. This was a separate registered decision. |

With forecasts fixed, evaluate paired individual loss using the full survey design. Respondents outside the scored domain contribute zero on the full PSU frame. Use stratified cluster covariance and Student t with degrees of freedom equal to the number of PSUs minus the number of strata. To compare absolute rate errors near zero, form a simultaneous Bonferroni rectangle for the reference signed error e and the mean forecast shift d. Project the minimum and maximum of abs(e + d) − abs(e) over its boundaries and kinks. The hash-sampling probabilities are 0.20 for development, 0.50 for the train-role re-evaluation, 0.70 for the common fresh assessment and 0.85 for all nonfinal fresh respondents. The 499-person historical domain uses probability 1.

For E5 joint uncertainty, delete each of 101 panel PSUs and each of 1,833 fresh-sample PSUs in turn. Inflate the other PSUs within the affected stratum, refit each date-specific update and recompute assessment weights. The same fresh-sample perturbation affects fresh calibration and assessment, retaining their covariance. There are 1,934 replicates per contrast and 1,803 design degrees of freedom. Historical model fits and assigned roles stay fixed. E5 registered one primary contrast, fresh-source odds versus E3. Other intervals are pointwise exploratory comparisons.

## 4. E1 and E2. What does personal history add?

### E1. One earlier answer

Let p be the frozen 25-feature parent probability and h the most recent valid answer from the same person, coded 0 or 1. Issue q = p + α(h − p). Fit α on outer-held predictions for the panel training respondents using the weighted sum of (h − p)(y − p) divided by the weighted sum of (h − p)², constrained to [0, 1]. The fitted α was 0.28210687083664526. A missing h returns p. For historical evaluation, use the separate 23-variable transport baseline, the participant’s 2016 answer and the α fitted in 2024. Freeze the predictions before reading the selected 2020 evaluation outcomes.

| Evaluation cohort | Forecast | Brier | Predicted yes (%) | Observed yes (%) | Absolute error (pp) |
| --- | --- | --- | --- | --- | --- |
| 2024 development | Baseline | 0.082267 | 9.837 | 9.850 | 0.013 |
| 2024 development | Own history | 0.076473 | 10.798 | 9.850 | 0.948 |
| 2020 historical | Baseline | 0.061379 | 9.715 | 7.118 | 2.597 |
| 2020 historical | Own history | 0.056959 | 9.788 | 7.118 | 2.669 |

The design-based 95% intervals for ΔBrier were [−0.013931, +0.002343] in development and [−0.009706, +0.000864] in the historical comparison. Both met individual noninferiority. Neither interval established superiority. The earlier response helped distinguish people, but the shift in the overall mean was unfavorable on these cohorts.

Copying the prior answer without shrinkage gave Brier 0.139446 and 0.108472. Exchanging prior responses between comparable people gave 0.091685 and 0.069518. The exchange keeps wave, item, mode, age group and training-defined baseline-risk tertile fixed. The risk cutoffs were 0.07278845 and 0.11965178. The diagnostic calculates expected individual loss over eligible other donors and uses 256 cyclic exchanges for aggregate error. Of 421 valid development cases, 46 changed from yes to no and 22 from no to yes. All four binary completions of the two missing outcomes retained the direction of the individual gain. The group-error conclusion could change sign. The archived results also contain half strength, older history and prespecified two-wave combinations.

### E2. A fixed population intercept

The four factorial arms are A, frozen boosting probability p, B, E1 personal-history blend q, C, A with a fitted intercept, and D, B with a fitted intercept. For the relevant probability vector solve the equation weighted mean of sigmoid(logit(p) + δ) = weighted mean of y. Use the same 298 source-panel calibration respondents and 2024 panel weights for both intercepts. There were 33 positive contact outcomes, weighted prevalence 11.7484% and Kish effective sample size 165.59. The A and B offsets were +0.06403979 and −0.0000528136. Reuse these 25-input source intercepts on both evaluation cohorts. A separately fitted 23-input offset is a sensitivity analysis.

| E2 arm | 2024 Brier | 2024 absolute error (pp) | 2020 Brier | 2020 absolute error (pp) |
| --- | --- | --- | --- | --- |
| A | 0.0822673 | 0.013001 | 0.0613795 | 2.596688 |
| B | 0.0764732 | 0.947963 | 0.0569586 | 2.669299 |
| C | 0.0822149 | 0.538749 | 0.0616545 | 3.139525 |
| D | 0.0764731 | 0.947528 | 0.0569583 | 2.668891 |

The prespecified comparison D minus B changed group absolute error by −0.000435 pp in 2024 and −0.000408 pp in 2020. Only the historical cohort passed the rate criterion. Matching the source mean adds almost nothing to B when its fitted offset is already near zero. Other contrasts isolate history, calibration and their interaction. The interaction uses a simultaneous rectangle over four moments.

The age-residual version shrinks an age group’s residual toward the overall residual using 20 effective observations. Multiaccuracy adjusts the largest weighted residual among eligible overall or age groups. Multicalibration adds the three fixed training-risk bins within each group. Use effective sample size ≥25, tolerance 0.01, at most 100 updates and a fixed tie order. Age groups with fewer than 20 valid respondents are omitted from comparative age claims.

## 5. E3. Predicting forward across waves

Fit using the 2,670 eligible 2020 panel records and their 2016 history. The primary base learner is the 23-variable boosted model. For each original 2016 person ID, interpret the first eight bytes of SHA-256 of `g8-forward-2016-id-v1|{person}` as a big-endian integer and take the remainder modulo 5. An assessment respondent’s entire historical fold is excluded from their fit. For an inner out-of-fold prediction exclude both the outer and inner fold. Estimate the Platt and history parameters on these cross-fitted historical predictions. Fresh recruits use the negative of their 2024 ID as a distinct synthetic fold key. Forecasts for new recruits fall back to their profile probability before rolling updates.

| Method | Probability for a known previous answer h |
|---|---|
| A | Platt calibrate the profile-only historical model by fitting an intercept and a slope on its log odds. Call this probability p. |
| T | Weighted 2020 event rate among respondents with 2016 history h. |
| B | p + α(h − p), with α refitted on the 2020 outer-excluded data. This coefficient is fold-specific. |
| Full conditional logit | sigmoid(a₀(1 − h) + a₁h + β logit(p)). Fit the two history-specific intercepts and shared slope by weighted logistic likelihood. |
| C | Equal-weight average of T and the full conditional-logit probability. A separate-slope model, an additive correction to B and a regularized logistic base with C = 0.1 are development controls. |

All history-aware rules fall back to A for missing h. The pre-interview estimate uses the prior election history known by the end of the person’s pre-election interview. The pre-election common shift is zero because a contemporaneous external rate for the same item and population was unavailable. The in-field forecast is issued at the start of the target’s post-election interview day. Development controls repeated the boosted and logistic bases under three prespecified fold salts. The fold coefficients and alternate splits are in `reference/upstream/g8_diagnostics/g8_e3/evidence/`.

| Pre-interview method | Development Brier | Re-evaluation Brier | Development absolute error (pp) | Re-evaluation absolute error (pp) |
| --- | --- | --- | --- | --- |
| T | 0.080431 | 0.074380 | 3.027 | 3.680 |
| B | 0.076033 | 0.077839 | 2.379 | 3.365 |
| C | 0.075619 | 0.075097 | 2.988 | 3.637 |

C minus T gave ΔBrier −0.00481 (95% interval −0.00794 to −0.00168) in development and +0.00072 (−0.00134 to +0.00277) in the re-evaluation group. Compared with B, C raised aggregate error by 0.61 pp and 0.27 pp. The E3 previous-day additive update reduced B’s rate error from 2.379 to 0.952 pp in development and from 3.365 to 1.984 pp in re-evaluation. These two target groups already contributed outcomes to earlier nonfinal project work. The locked final-subset forecast hash for 298 panel respondents is `7ab5170dd5bcabc495675a6e1824da9efc7e7922a50670b4c12aa926b958b438`. The final outcome join is tested with synthetic records only.

## 6. E4. Updating forecasts during fieldwork

For a target issued on calendar day D, take other eligible calibration respondents whose interview end day plus assumed lag L is strictly earlier than D. Same-day finishes are excluded under the primary calendar-day rule. With no eligible reference response or missing issue day, issue B. For available positive calibration weights define Kish effective size as (sum of weights)² divided by sum of squared weights. Set shrinkage s = effective size / (effective size + 20). The reference forecast for a panel calibrator is fitted excluding both the target’s fold and the calibrator’s fold, with a single exclusion when they coincide.

| In-field method | Update at issuance |
|---|---|
| E3 additive | Compute the available weighted mean of observed y minus historical transition-rate reference T. Add s times that residual to the target’s B, then clip to [0, 1]. |
| Own residual, additive | Replace T with calibrators’ own reference B. Clipping can place an observed event at probability zero. |
| E4 own residual, odds | Set target mean r = (1 − s) × weighted mean of reference B + s × weighted mean of y. Solve for δ such that the weighted mean of sigmoid(logit(B) + δ) over available calibrators equals r. Issue sigmoid(logit(B for the target) + δ). |
| History-stratified odds | Fit the common δ, then shrink the offsets within each previous-answer group toward that common value. |

The intervening diagnostics tested a support-dependent blend of B and C, reference-mean matching, additive and odds corrections, partial pooling by history and a same-fold restriction. An independent check recomputed 138 scores. Changing future calibration answers left prior forecasts unchanged over 5,526 comparisons. A clock sensitivity compared raw interview times, times shifted by `(V243008 − 1) × 3,600 seconds`, and the intersection of the two orderings at lags 0, 6 and 24 hours. Question durations supplied another timing diagnostic. The records establish interview timing. System receipt and forecast publication are separate events.

### Contact in ANES 2024

The table compares the same people and target dates under the previous-day E3 and E4 rules. A certain error occurs when a forecast assigns probability zero to the observed outcome.

| Contact evaluation | Valid n | Yes | E3 / E4 Brier | E3 / E4 absolute error (pp) | E3 / E4 certain errors |
| --- | --- | --- | --- | --- | --- |
| Panel development | 421 | 52 | 0.076118 / 0.075598 | 0.952 / 0.434 | 0 / 0 |
| Panel re-evaluation | 1051 | 105 | 0.076938 / 0.076070 | 1.984 / 1.483 | 1 / 0 |
| All fresh recruits | 2330 | 232 | 0.078052 / 0.077150 | 1.020 / 0.656 | 4 / 0 |
| Fresh web recruits | 1536 | 160 | 0.082741 / 0.081458 | 0.787 / 0.379 | 4 / 0 |
| Fresh in-person recruits | 794 | 72 | 0.071110 / 0.070527 | 1.450 / 1.138 | 0 / 0 |

Fresh web and fresh in-person recruits are subgroups of the fresh population. The three principal ANES evaluations are panel development, panel re-evaluation and all fresh recruits. In the full fresh population, Δabsolute rate error was −0.364 pp. The fixed-calibration 95% interval was [−0.444, +0.444] pp. Re-estimating calibration and assessment together widened it to [−1.178, +1.178] pp. The separate E4 joint analysis used these three ANES populations and the two external cohorts below across three items. None of the 15 contrasts met both thresholds.

### Transfer to independent survey cohorts

Fit a new reduced model on GSS 2014 using age, years of education and region. Encode age as 18–34, 35–54, 55–64 or 65+ (valid through 100), education as <12, 12, 13–15 or ≥16 years (valid 0–20), and region as Northeast, Midwest, South or West. Give each field an explicit unknown category. Fit one weighted L2 logistic model per item, with C = 1, lbfgs, tolerance 0.00000000001 and 2,000 maximum iterations. Normalize training weights to mean one. A protocol addendum recorded four common regions before the new assessment outcomes were scored. It maps earlier Census divisions 1–2 to Northeast, 3–4 to Midwest, 5–7 to South and 8–9 to West.

| Item | GSS 2014 fit field | Valid fit n / yes | ANES–GSS 2020 assessment | GSS 2024 assessment |
|---|---|---|---|---|
| Contact | cntctgov | 1,240 / 228 | V202034 | modelobby |
| Protest | joindem | 1,240 / 63 | V202025 | modeprot |
| Petition | signdpet | 1,235 / 398 | V202026 | modepet |

In 2014, code 1 indicates the action in the past year. Codes 2 through 4 refer to more distant action, willingness to act or unwillingness. In joint 2020 use ANES codes 1 and 2 for yes and no. In GSS 2024, codes 1, 2 and 3 indicate offline only, online only or both. Code 4 means neither. The GSS contact questions cover a broader set of officials than the ANES federal-contact question.

For joint 2020, link earlier 2016/2018 GSS profiles using YEARID. Advance age to 2020, capped at 89. For GSS 2024 use contemporaneous reported profiles. Whether those fields were available before the original interview is undocumented. Retain positive survey weights and usable interview dates. Assign calibration when the full SHA-256 integer of `g8-e4-ext-cal-v1|{dataset}|{integer ID}` modulo 5 equals zero. All other eligibles enter assessment. Calibration weights are one. In the additive external comparator, substitute the 2014 weighted item prevalence for the historical transition reference. The table reports odds minus additive under the prior-day rule.

| External cohort and item | Valid n | ΔBrier | Δabsolute error (pp) | Fixed-stream 95% interval (pp) | Joint 95% interval (pp) |
| --- | --- | --- | --- | --- | --- |
| Joint 2020 contact | 921 | -0.005271 | -3.067 | [-3.378, -1.019] | [-4.467, +4.467] |
| Joint 2020 protest | 921 | +0.001655 | +1.028 | [-1.318, +1.318] | [-2.128, +2.128] |
| Joint 2020 petition | 921 | -0.005849 | -3.984 | [-4.225, -1.975] | [-5.157, +4.788] |
| GSS 2024 contact | 1220 | -0.000025 | -0.618 | [-2.291, +2.291] | [-3.601, +3.601] |
| GSS 2024 protest | 1215 | +0.000669 | -1.034 | [-1.333, +1.333] | [-1.856, +1.856] |
| GSS 2024 petition | 1201 | +0.000271 | -1.438 | [-2.270, +2.270] | [-3.895, +3.895] |

These external results measure transfer of the update procedure with reduced predictors and different sampling and question definitions. The SQLite replay separately exercised local receipt and publication, strict timestamp ties, duplicate and conflicting deliveries, late and out-of-order records, concurrent deduplication and repeat issuance. It issued 11,415 forecast pairs across the three items and reproduced the stored probabilities. Elapsed local processing times vary by run. No service-level latency distribution can be derived for the original surveys.

## 7. E5. Calibration source, transition model and delay

### A common assessment for competing calibration sources

Reserve all 400 fresh calibration-role respondents. Evaluate every arm below on the same fresh train and development respondents, dates and assessment weights. Of 1,931 forecasts, 1,930 had valid contact outcomes and 201 were positive. The unweighted yes rate was 10.415% and the weighted rate 9.370%. The earlier panel source had 297 eligible respondents and 33 events, with a weighted rate of 11.218% using prior-wave weights. The fresh source had 387 eligibles and 30 events, or 7.752% with unit weights. Eligibility for an individual forecast also depends on its issue date.

| Arm in scores.csv | Calibration or adjustment | Predicted yes (%) | Signed error (pp) | Absolute error (pp) | Brier | Certain errors |
| --- | --- | --- | --- | --- | --- | --- |
| B | Pre-interview baseline | 11.425 | +2.055 | 2.055 | 0.082817 | 0 |
| E3 | Panel, additive against T | 9.911 | +0.541 | 0.541 | 0.082406 | 3 |
| E4 | Panel, odds against B | 9.516 | +0.146 | 0.146 | 0.081633 | 0 |
| masked_odds | Mask panel history, odds | 9.667 | +0.297 | 0.297 | 0.081752 | 0 |
| masked_add | Mask panel history, additive | 9.328 | -0.042 | 0.042 | 0.082529 | 7 |
| panel_uniform | Mask panel history, unit weights, odds | 10.273 | +0.903 | 0.903 | 0.082376 | 0 |
| fresh | Fresh recruits, unit weights, odds | 7.397 | -1.973 | 1.973 | 0.081563 | 0 |
| match_day_panel | Panel, day matched | 9.168 | -0.202 | 0.202 | 0.082356 | 0 |
| match_day_fresh | Fresh, day matched | 8.580 | -0.790 | 0.790 | 0.081614 | 0 |
| match_day_age_panel | Panel, day and age matched | 10.299 | +0.929 | 0.929 | 0.082597 | 0 |
| match_day_age_fresh | Fresh, day and age matched | 7.961 | -1.409 | 1.409 | 0.081967 | 0 |
| masked_age | Masked panel, partially pooled age adjustment | 9.241 | -0.129 | 0.129 | 0.083187 | 0 |

The fresh source improved individual Brier slightly relative to panel E4 while moving the predicted response rate from 9.516% to 7.397%. The masked additive arm obtained rate error of 0.042 pp and assigned zero probability to the observed outcome for seven people. The aggregate rate and individual probabilities answer different questions, even on identical respondents.

The table gives all 16 joint delete-one-PSU contrasts. Read each row in its stated direction because the two adoption thresholds are directional. A displayed zero after rounding should be evaluated using the full-precision CSV.

| Candidate minus comparator | ΔBrier | 95% interval | Δabsolute error (pp) | 95% interval (pp) | Both criteria met |
| --- | --- | --- | --- | --- | --- |
| fresh minus E3 (primary) | -0.000842 | [-0.003031, +0.001346] | +1.432 | [-4.662, +7.052] | No |
| E4 minus E3 | -0.000773 | [-0.001658, +0.000113] | -0.395 | [-1.204, +1.204] | No |
| fresh minus E4 | -0.000070 | [-0.001999, +0.001860] | +1.827 | [-4.147, +6.546] | No |
| B minus E3 | +0.000411 | [-0.000325, +0.001146] | +1.513 | [-3.579, +5.033] | No |
| B minus E4 | +0.001184 | [-0.000234, +0.002602] | +1.908 | [-3.854, +5.294] | No |
| E3 minus E4 | +0.000773 | [-0.000113, +0.001658] | +0.395 | [-1.204, +1.204] | No |
| masked_add minus E3 | +0.000123 | [-0.000344, +0.000590] | -0.499 | [-2.272, +2.272] | No |
| masked_add minus E4 | +0.000895 | [-0.000042, +0.001833] | -0.104 | [-1.204, +1.204] | No |
| masked_odds minus E3 | -0.000654 | [-0.001748, +0.000439] | -0.245 | [-1.715, +1.715] | No |
| masked_odds minus E4 | +0.000119 | [-0.000303, +0.000540] | +0.150 | [-0.945, +0.945] | No |
| panel_uniform minus E3 | -0.000030 | [-0.001856, +0.001796] | +0.361 | [-2.264, +2.264] | No |
| panel_uniform minus E4 | +0.000742 | [-0.000666, +0.002150] | +0.756 | [-2.348, +2.348] | No |
| masked_odds minus masked_add | -0.000777 | [-0.001879, +0.000325] | +0.255 | [-0.731, +0.731] | No |
| panel_uniform minus masked_odds | +0.000624 | [-0.000599, +0.001847] | +0.606 | [-2.081, +2.081] | No |
| fresh minus panel_uniform | -0.000812 | [-0.003693, +0.002068] | +1.070 | [-5.062, +7.450] | No |
| fresh minus masked_odds | -0.000188 | [-0.002293, +0.001916] | +1.676 | [-4.423, +6.810] | No |

When both sources had masked history and unit weights, matching the smaller count per completion day retained 202 people per source. Matching by day and pre-interview age retained 155 per source. Rank eligible records by SHA-256 of the fixed prefix `g8-e5-date-match-v1|` and the numeric ID. The count is determined when a day closes. Across 32 alternative deterministic draws, the fresh-source Brier was lower 30 times with day matching and 26 times with day-and-age matching. Both endpoints improved in 14 and 9 draws, respectively. These are sensitivity counts on reused respondents.

For E4 minus E3, panel calibration accounted for 42.2% of the variance of the paired Brier difference and assessment for 57.8%. For the change in the mean predicted rate, the panel calibration component was 98.7%. The latter is a variance fraction for the forecast-rate change, distinct from the variance of the absolute rate error. Enlarging only the assessment cohort would leave substantial calibration-source variation.

### History and preservation of the marginal probability

Set m equal to A. Estimate π, the probability that the previous response was yes given m, by historical weighted logistic regression. Estimate γ, the log-odds difference between the two history states, from the fitted conditional history model. Solve simultaneously for q₀ and q₁ such that (1 − π)q₀ + πq₁ = m and logit(q₁) − logit(q₀) = γ. Issue the probability for the known history state, or m for missing history. One alternative halves γ. A second limits the full conditional forecast to the interval between m and the previous binary answer.

| Pre-interview method | Development Brier | Re-evaluation Brier | Development absolute error (pp) | Re-evaluation absolute error (pp) |
| --- | --- | --- | --- | --- |
| A (No personal history) | 0.080678 | 0.088687 | 2.007 | 3.093 |
| T (Transition rate) | 0.080431 | 0.074380 | 3.027 | 3.680 |
| B (Profile and history blend) | 0.076033 | 0.077839 | 2.379 | 3.365 |
| C (Half transition, half conditional logit) | 0.075619 | 0.075097 | 2.988 | 3.637 |
| full (Full conditional logit) | 0.074659 | 0.079802 | 2.950 | 3.595 |
| transition (Marginal-preserving transition) | 0.074633 | 0.079974 | 2.945 | 3.588 |
| transition_half (Half the log-odds gap) | 0.074986 | 0.082612 | 2.475 | 3.325 |
| limited (Bounded conditional probability) | 0.074659 | 0.079802 | 2.950 | 3.595 |

The marginal-preserving transition minus T gave ΔBrier −0.005799 (95% interval −0.011674 to +0.000076) in development and +0.005594 (+0.001353 to +0.009835) in re-evaluation. Among the 76 development respondents with previous yes, Brier fell from 0.22870 to 0.18126. Among 176 previous-yes respondents in re-evaluation it rose from 0.23453 to 0.25393. Halving γ still yielded a re-evaluation Brier of 0.082612. These results favor retaining B for future pre-interview comparisons.

### Protest, petition and reporting delay

| Outcome or diagnostic | Findings on fresh respondents |
|---|---|
| Protest, 2,328 valid and 92 yes | E3 to E4 Brier fell from 0.030166 to 0.028750. Of the 1,126 people assigned zero by E3, 30 reported participating. That subset accounted for 12.7% of the Brier improvement, and the other respondents for 87.3%. Aggregate error rose from 0.720 to 0.928 pp. In the zero group, E4 weighted AUC was 0.562 (95% interval 0.390 to 0.735). A simple 0.001 floor on E3 yielded Brier 0.030148. |
| Petition, 2,327 valid and 422 yes | E3 to E4 Brier changed from 0.129275 to 0.129254. Overall absolute error rose from 1.834 to 2.363 pp, while the mass-weighted mean of the two period absolute errors fell from 2.870 to 2.520 pp. E3’s early signed error of +5.302 pp and late error of −0.931 pp partly canceled. The cutoff was 27 November 2024, 14 days after the first eligible panel completion. The two periods contained 1,078 and 1,249 valid respondents. |
| Other update windows | Compare cumulative odds, a rolling 14-day estimate with cumulative fallback, an age-specific update with 20 pseudo-observations and a blend of recent and cumulative log-odds offsets. The recent offset receives weight I/(I + 10), with I = effective size × r × (1 − r). The recent-only petition arm had overall absolute error of 3.365 pp. |

For contact, keep the identical 2,330 valid fresh recruits and vary only how early prior completions qualify for the calibration stream. A lag of zero still requires completion on a strictly earlier calendar day.

| Assumed additional lag | With a prior response / 2,330 | E4 Brier | E4 absolute error (pp) |
| --- | --- | --- | --- |
| 0 days | 2,237 | 0.077150 | 0.656 |
| 7 days | 1,755 | 0.077707 | 1.035 |
| 30 days | 689 | 0.078204 | 1.960 |

The nested groups comprised 93 people with no update under any lag, 482 with coverage at lag zero only, 1,066 with coverage through seven days and 689 with coverage through 30 days. On changing from zero to 30 days, the two groups losing coverage contributed +0.001116 to the population Brier change. The always-covered group contributed −0.000062, giving a total increase of +0.001054. Among the 689 always covered, give every lag the count available at 30 days, use the latest eligible responses with deterministic ID ties and assign unit weights. Brier was then 0.070644, 0.070387 and 0.070660 at lags zero, seven and 30. Loss of coverage and age of information have different empirical consequences here. These lags are assumed scenarios.

## 8. Verification and output inventory

All paths below are relative to the directory supplied with `--work`, except where identified as kit files. Files under `reference/` are the published controls. Files under `run/` contain working inputs and regenerated outputs. The English edition checks each nested inventory immediately after unpacking it, then keeps the E4 and E5 manifests under separate names where their published paths overlap.

| Check | Evidence after an all-stage run |
|---|---|
| Public baseline | 19 field-level SHA-256 values and a deterministic projected ZIP match `public_baseline_lock.json` in the kit. The full deployment fit and held-person refits are required when the projected cache is absent. |
| E1 | `run/early/e1-results/{prediction_lock,results,independent_checks}.json`. Compare both cohorts, panel flow, prediction lock, independent paired scoring and a second freeze. |
| E2 | `run/early/e2-results/{arm_scores,factorial_contrasts,age_groups,secondary_contrasts}.csv`. Four byte-matched tables and the historical prediction-content lock. |
| E3 | `run/early/first/e3/{nonfinal,fits,lock,verification,join-verification}.json`. Independent builds agree on 118 arrays comprising 61,800 elements. The final prediction-only hash in Section 5 is checked. |
| E3 to E4 diagnostics | Under `run/upstream/g8_diagnostics/private/`, compare the three item summaries, same-fold summary, clock, joint-PSU analysis and independent validation. Seven deterministic JSON results. |
| E4 | `run/e4/evidence/` includes `anes_results.json`, `external_results.json`, `response_composition.json`, `joint_psu_e4.json`, `paired_results.csv` and `receipt_replay.json`. All 11 experiment outputs are newly written in a full or E4-only replay. Two protocol records supply the frozen inputs. Check the nine ANES and six external forecast-block hashes, 234 independent paired contrasts and local event-order checks. |
| E5 | `run/aggregate/` contains the five CSVs below and eight required generated JSONs. Check the 19 numerical blocks in `lock.json`, 68 fixed-forecast contrasts, 16 joint contrasts, matching sensitivity and independent chronological replay. |
| Survey and estimation code | E1 and E2 under `reference/upstream/g8_diagnostics/g8_e2/`, with E1 nested at `e1/`. E3 under its sibling `g8_e3/`. E4 under `reference/e4/code/`. E5 under `reference/method/`. The stage-specific `protocol.json` files record original hypotheses and hyperparameters. |
| Completion status | `verification.json` lists the stages, input hashes and final outcome count. The kit’s `verified_replay.json` records previously verified fingerprints and the English-edition audit. |

| Regenerated E5 CSV | Data rows | SHA-256 |
|---|---|---|
| scores.csv | 157 | `0016a65d62ef8ef6c5c755c7d1967c2f405be5ab3e8a91f5e6dabf6788c1cbf4` |
| conditional_contrasts.csv | 68 | `762aeaa05b0cab38750a008a7d8d7b8124c9603833c040c2c8f08aaa373a66d5` |
| joint_contrasts.csv | 16 | `05513488fb7c57e5cdd1e8e311c04eb4285d977d30e3bd799e5e66d9a054f21d` |
| matching_sensitivity.csv | 64 | `57b03eb5ec0e17bc3131eb3df97f0067efa985806832a9aa9092bcc346784bba` |
| variance_scenarios.csv | 21 | `3dc18fbffd08dc05d375630ddb6a342f6c0ed5449e818f2f3e2c1fa1fc1890cb` |

The E5 score key is `item,cohort,arm`. The principal columns are `n,yes,obs_pct,pred_pct,signed_pp,abs_pp,brier,raw_logloss,certain_wrong,n0`. The eight generated JSON files are `training.json`, `lock.json`, `evaluation_checks.json`, `protest.json`, `petition.json`, `delay.json`, `variance_components.json` and `independent_audit.json`. The historical archive’s `clean_reproduction.json` provides the expected inventory. The runner fails if any required JSON is missing. Recorded wall-clock values vary. Forecast arrays, loss tables, survey-design results and deterministic replay checks have fixed references.

If a public download fails its checksum, compare its release date and verify that the returned object is a complete ZIP. If cohort counts differ, check unpadded IDs, the hash threshold, recruitment-component codes, the current-item mask and the strict prior-day comparison. If integer counts agree but the first mismatching array contains probabilities, first check Python, NumPy, SciPy, scikit-learn, BLAS and thread count against the reference environment. The original E5 archive in the kit has SHA-256 `ed6a14b449fc3bd9ff4b3905cccc2d59ace6705d4f84950a834284d95c989689`.

### Independent audit of all 157 score rows

From the extracted kit directory, run the following after a successful full or E5-only run.

```bash
python audit_scores.py --work ../g8_run
```

The audit reads the original 2024 Stata weight, response-mode and recruitment fields, reconstructs the parent role for every eligible respondent and selects only nonfinal response rows. It verifies ten columns per E5 score row from the archived-format forecast arrays and the official survey responses. This includes respondent and yes counts, predicted and observed rates, signed and absolute errors, Brier, raw log loss, certain errors and zero-probability counts. It also checks the common assessment against the original fresh train and development IDs. Regenerating the uncertainty intervals is part of the main runner. An independent audit of the release rejected a changed Brier score, a suppressed E4 stage and a missing E5 JSON output.

### Decisions that still require new evidence

1. On a new wave, issue B before the post-election interview and issue E3 and E4 side by side at identical times during fieldwork. Judge contact using both prespecified endpoints.
2. Measure early-fieldwork calibration coverage and source composition. The uncertainty analysis identifies variation in the calibration sample that a larger evaluation sample alone cannot resolve.
3. Compare personalized forecasts against T separately among those who previously answered yes and no. For protest, retain zero-probability errors and ranking diagnostics. For petition, retain both pooled and period-specific signed and absolute errors.
4. Coordinate any one-time outcome join across the parent study’s 661 final respondents and the nested 298 G8 panel forecasts. Confirmation on a new wave and measurement of actual ingestion delay are still open. The archived results establish retrospective, nonfinal performance.
