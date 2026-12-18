# ChatGPT vs. Gemini — Issue #3: Data Transformation

**Course:** COMP 333 · **Project:** Electricity Consumption Prediction in Québec · **Date:** December 16, 2026

> **Input data:** the final pipeline runs on the **cleaned** dataset from Issue #2 (`cleaning.clean_data()`: training-fitted weather imputation, empty precipitation column dropped, all rows and targets kept). The ChatGPT/Gemini comparison runs (sections 1–6) were done before cleaning was available and use the **integrated** dataset, so they are compared with our pipeline on the same integrated data. The final implementation requires the Issue #2 cleaning pipeline to ensure consistent preprocessing across all subsequent stages

## 1. Summary

| Pipeline | Validation RMSE | Δ vs. baseline | Test RMSE | Δ vs. baseline |
|---|---:|---:|---:|---:|
| Baseline (Issue #1) | 107.23 | — | 34.87 | — |
| ChatGPT's pipeline, run unchanged | 21.96 | −85.27 | 8.93 | −25.93 |
| Gemini's pipeline, after a 2-line API fix | 27.53 | −79.70 | 8.68 | −26.19 |
| Our pipeline, integrated data (same input as the LLM runs) | 18.79 | −88.44 | 8.91 | −25.95 |
| Cleaning only (Issue #2) | 106.21 | −1.02 | 32.10 | −2.76 |
| **Final: cleaning + transformation (`src/transformation.py`)** | **19.03** | **−88.20** | **9.24** | **−25.62** |

> **Retrospective reference.** Like the Issue #1 baseline, these scores use the *observed* weather of the hour being predicted, which would not be available one hour ahead. They measure the effect of the transformations under the baseline's setup, not a deployable forecast. Issue #4 removes the same-hour weather columns.

All were run in the same environment (repository `requirements.txt`: scikit-learn 1.10.0, pandas 3.1.2, NumPy 2.5.5) on the same rows, split and model. RMSE is on the original consumption scale; negative Δ = improvement.

Every decision was made on **validation RMSE only**. Gemini's pipeline has the lowest test RMSE (8.68), but it is not selected, because its validation RMSE is clearly worse (27.53 vs. 18.79 on the same integrated data) and choosing by test score would be tuning on the test set. On test, the three pipelines are within 0.25 of each other.

On cleaned data the final pipeline is 0.24 worse on validation than on integrated data. Cleaning improves the baseline (−1.02), but once target lags are present, median-filled weather values carry slightly less information than leaving them missing (the model handles missing values natively). The difference is small, and the stages are kept in the team's order: cleaning, then transformation.

## 2. Models and setup

| | ChatGPT | Gemini |
|---|---|---|
| Model | GPT-6.2 Astra, high reasoning effort (paid) | Gemini app, free plan ("Auto"; exact model not shown) |
| Prompt | Identical file `transformation_prompt.md`, attached with the same one-line message | Same |
| Asked for the repository? | Yes; it was given the repository and branch | No; it assumed the helper-function signatures |
| Ran its own code on the data? | Yes, and reported measured RMSE | Syntax check only; no RMSE reported |

The two models were not on equal tiers (paid vs. free), matching the team's setup for Issue #1. This likely explains part of the quality gap and is a limitation of the comparison.

## 3. Forecast setting (human decision)

ChatGPT built an **hour-ahead** forecast: to predict hour *t* it uses the meter reading from hour *t−1*. Gemini did the same (1-hour lag) without stating it. Neither framing was specified in the prompt, so we made this a deliberate decision rather than accepting it silently:

- **Adopted: hour-ahead.** The Issue #1 baseline already uses *observed* weather at the predicted hour, which is only consistent with a very short horizon. A day-ahead forecast would need forecast weather. Even one hour ahead, the observed weather of the predicted hour is not yet known, so the 19.03 / 9.24 result is a retrospective reference; Issue #4 drops those columns for the deployable feature set.
- **Secondary result: day-ahead** (no input newer than 24 h). Measured with the same model: validation 33.76, test 14.49. ChatGPT's capping and sensor features did *not* help in that setting (validation 33.98 and 39.53). The day-ahead variant is harder and more realistic for planning demand-response events, but is not the project's main setting.

The team (Issues #4 and #5) should build on the same hour-ahead setting.

## 4. Recommendation comparison

| Topic | ChatGPT | Gemini | Decision and evidence |
|---|---|---|---|
| Log target | `log1p`, invert with `expm1`; tested last | `log1p`, bundled with scaling in one step; tested last | **Kept, applied first.** −19.16 validation on its own (cleaned data). |
| Target lags | 1 h, 24 h, 168 h, exact-timestamp lookup | 1 h, 24 h, 168 h, exact-timestamp lookup | **Kept.** Both agree; 1 h lag is the largest single gain (−52.52 on cleaned data). |
| Rolling means | 3 h, 24 h, 168 h over [t−w, t) | 3 h, 24 h over [t−w, t−1h] | **168 h kept.** 24 h kept on integrated data (−0.04) but rejected after cleaning (+0.15). 3 h rejected (+0.15 on integrated data). |
| Demand-response events | Previous-hour flags; current-hour flags only if the schedule is published in advance | Current-hour flags + training-fitted frequency encoding of `challenge_type` | **Current-hour flags kept (−9.18 on cleaned data).** Verified that Hydro-Québec notifies participants the day before an event, so they are known at forecast time. Frequency encoding rejected (0.00, duplicates `challenge_flag`). |
| Building telemetry | Previous-hour thermostat/indoor/outdoor readings | Same-hour readings, median-imputed | **ChatGPT's previous-hour version kept (−1.37 on cleaned data).** Gemini's same-hour version would leak information not yet available at forecast time; it was rejected by its own pipeline anyway. |
| Client count | Previous-hour count; count × heating demand | z-score and growth ratio | **Rejected.** Every client-count variant worsened validation (ChatGPT's own run: +70.2 and +69.1 against its retained model). |
| Cyclical sin/cos | Keep hour pair; weekday/month pairs no gain | Recompute all three pairs | **Rejected** (+0.48). |
| Scaling | Not needed for a tree model | Standardize on training statistics | **Tested, not applied.** Trees ignore feature scale; the small differences (−0.17 on integrated, +0.15 on cleaned data) come from histogram binning, not a real effect. |
| Substation encoding | Native categorical | Native categorical | **Native categorical** (one-hot tested: 0.00). |
| Training spikes | Cap labels at the per-substation 99.9th training percentile | — | **Rejected after cleaning (+0.40).** It was a marginal keep on integrated data (−0.02). Issue #2 keeps all targets, so the spikes are still present; capping simply no longer helps once weather values are imputed. |
| Holiday flags / empty precipitation | Keep both holiday flags (they disagree on 216 rows) | Merge holidays; drop `calendar_is_holiday` and precipitation | **Handled by other stages.** Issue #2 drops the empty precipitation column. Dropping `calendar_is_holiday` (−0.10 on integrated data) is left to feature selection (#4). |

## 5. How each recommendation was validated

1. **Reproduction.** ChatGPT's script was run unchanged; its CSV was reproduced exactly (maximum RMSE difference 0.0). Gemini's script crashed unchanged (`TypeError` in `prepare_features`); see section 6.
2. **Same-footing comparison.** Each LLM's ideas were re-tested inside one pipeline with the same model, split and order, so the measured change belongs to the idea and not to other differences between the scripts.
3. **Leakage check.** Every lag, rolling-mean and previous-hour sensor value in the final pipeline was recomputed by brute force for 2,000 random rows (26,000 values): 0 mismatches. Rolling windows exclude the predicted hour; all lookups use exact timestamps, so the 353 missing hours per substation never shift a lag onto the wrong hour.
4. **Claims checked against sources.**
   - ChatGPT stated that the dataset authors describe the ~32.2 MWh reading as an impossible metering anomaly. Confirmed in the dataset's repository (github.com/jupall/lcpr-data), which does not, however, name the substation or date; linking it to substation A on 2022-08-10 is ChatGPT's inference.
   - The decision to use current-hour event flags rests on Hydro-Québec's published notification policy (participants are notified the day before an event).

## 6. Corrections made to LLM output

| LLM | Problem found | Correction |
|---|---|---|
| Gemini | Called `prepare_features(df, features, target)` expecting `(X, y)` and `make_model(random_state=42)`; the real functions take `(df, features)` → `X` and no arguments. The script crashed. | Two-line fix in a copy, to measure its approach; the original is kept verbatim in `prompts/gemini/transformation.md`. |
| Gemini | Bundles several transformations per step (e.g. log + scaling; event flags + substation; client features + weather imputation), so a helpful change can be rejected together with a harmful one, and the CSV shows the previous score for rejected steps instead of the candidate's. | Every transformation is a separate step; rejected steps report their own measured RMSE. |
| Gemini | Uses same-hour building sensor readings as inputs. | Replaced by previous-hour readings (ChatGPT's approach). |
| ChatGPT | Selected features on the raw target and tried `log1p` last; training spikes then flow through the lag features, and some intermediate test RMSEs reach 79.5. | `log1p` is applied first; all later steps are selected on the log target. |
| ChatGPT | Left current-hour event flags off by default (`--known-schedule`). | Verified that events are announced in advance and included them (−9.18 validation). |
| Both | Assumed an hour-ahead horizon without saying so explicitly (Gemini) or as an unrequested design choice (ChatGPT). | Made it an explicit team decision (section 3) and reported the day-ahead alternative. |

## 7. Step-by-step results of the final pipeline (cleaned data)

A step is kept only if it lowers validation RMSE relative to the last kept step. "Δ vs. previous kept" for the cleaning row is relative to the Issue #1 baseline.

| Step | Decision | Validation RMSE | Δ vs. previous kept | Test RMSE | Δ vs. previous kept |
|---|---|---:|---:|---:|---:|
| baseline (Issue #1, integrated data) | — | 107.23 | — | 34.87 | — |
| cleaning (Issue #2) | input | 106.21 | −1.02 | 32.10 | −2.76 |
| log1p target | kept | 87.05 | −19.16 | 22.34 | −9.76 |
| + lag 1 h | kept | 34.52 | −52.52 | 12.76 | −9.59 |
| + lag 24 h | kept | 30.01 | −4.52 | 9.17 | −3.59 |
| + lag 168 h | kept | 29.95 | −0.05 | 8.89 | −0.28 |
| + rolling mean 24 h | rejected | 30.11 | +0.15 | 8.71 | −0.18 |
| + rolling mean 168 h | kept | 29.57 | −0.38 | 8.81 | −0.08 |
| + demand-response flags | kept | 20.39 | −9.18 | 8.83 | +0.02 |
| + previous-hour sensors (ChatGPT) | kept | 19.03 | −1.37 | 9.24 | +0.42 |
| + cyclical time | rejected | 19.51 | +0.48 | 8.95 | −0.29 |
| cap training spikes (ChatGPT) | rejected | 19.42 | +0.40 | 9.08 | −0.17 |
| check: standard scaling | not applied | 19.17 | +0.15 | 9.22 | −0.02 |
| check: one-hot substation | not applied | 19.03 | 0.00 | 9.24 | 0.00 |
| **final** | | **19.03** | **−88.20 vs. baseline** | **9.24** | **−25.62 vs. baseline** |

Leakage check repeated on the cleaned data: 0 mismatches in 26,000 recomputed feature values.

Full values: `results/transformation.csv`. LLM runs (integrated data): `results/chatgpt_transformation_run.csv`, `results/gemini_transformation_run.csv`.

## 8. Did using two LLMs help?

Yes, modestly. Both independently recommended the same core (log target, 1/24/168 h exact-timestamp lags, causal rolling means), which increases confidence in it. ChatGPT added the one adopted idea that neither we nor Gemini proposed (previous-hour sensor readings, −1.37 validation); its training-label capping helped marginally on integrated data but was rejected after cleaning and a stronger analysis: it asked for the code, measured results and stated its assumptions. Gemini contributed no adopted transformation: its additional ideas were redundant (0.00) or slightly harmful, and its code did not run against the project's functions. Comparing the two exposed the unstated forecast-horizon assumption and the leakage risk of same-hour sensor readings.

**Did the LLMs already know the dataset?** ChatGPT located the dataset's source repository and its note on the 32.2 MWh anomaly, with search-result links, which suggests web search rather than prior knowledge. Gemini's answer used only the information in the prompt and showed no dataset-specific knowledge.

## 9. Limitations and Final Pipeline Decisions

- The transformation pipeline produced a validation RMSE
  of 19.026203 and a test RMSE of 9.241027.

- Observed same-hour weather was retained for comparison
  with the original baseline. Issue #4 excluded these
  measurements to establish a more realistic forecasting
  setup.

- ChatGPT and Gemini were evaluated using different
  subscription tiers, which may affect the comparison.

- The independent LLM experiments used integrated data
  because the cleaning pipeline was not available at
  the time.

- The final implementation requires the Issue #2 cleaned
  dataset and preserves all 64,605 records.

- Transformation decisions were based on validation RMSE,
  not test RMSE.

- Issue #4 subsequently selected 21 predictors, achieving
  a validation RMSE of 18.356529 and a test RMSE of 9.200685.

- Final results and reproducibility checks are documented
  in `results/verification.md`.