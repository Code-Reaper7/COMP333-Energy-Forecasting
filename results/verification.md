# Issue #6 — Direct LLM Prediction and Verification

**Course:** COMP 333, Concordia University · **Project:** Electricity Consumption Prediction in Québec
**Branch:** `issue-6-llm-prediction` · **Date:** 2026-12-17

This document reports the direct LLM-prediction comparison (ChatGPT and Gemini), the dataset-awareness checks, the verification of the final pipeline (leakage, reproducibility, calculation accuracy), and a review of the LLM recommendations and human decisions across the pipeline stages.

## 1. Summary

| Model / predictor | Records | RMSE | MAE | Mean bias (pred − actual) |
|---|---:|---:|---:|---:|
| Baseline model (Issue #1) | 30 | 38.8619 | 24.9084 | +19.74 |
| Final pipeline (Issue #3 final, retrained) | 30 | 6.9423 | 5.2147 | +1.58 |
| ChatGPT (direct prediction) | 30 | 13.7160 | 10.5804 | +5.33 |
| Gemini (direct prediction) | 30 | **6.1746** | 4.7436 | +0.79 |

All four predictors are scored on the **same 30 held-out test records** with the same RMSE formula (`src/llm_prediction.py: rmse()`), on the original consumption scale. Full comparison file: `results/llm_comparison.csv`; per-row predictions: `results/llm_predictions.csv`.

Key findings:

- **Both LLMs beat the baseline without seeing any test target, but only Gemini matched the final pipeline.** Gemini reached RMSE 6.17 and ChatGPT 13.72, against baseline 38.86 and final pipeline 6.94; ChatGPT's 30-record error is about twice the pipeline's.
- **The LLM predictions are driven by the historical targets supplied as lag features** (`lag_1`, `lag_24`, `lag_168`, `roll_mean_168h`). Both models effectively performed a hand-computed lag-based forecast using the training-period tables in the prompt.
- **Gemini's 30-record RMSE is 0.77 lower than the final pipeline's.** This is a small difference on 30 records and is not evidence that an LLM generalises better: the pipeline's full-test RMSE over all 6,279 records is 9.2410, and the 30-record subset is not the full test set (on the full test set the baseline is 34.8655, not 38.8619).
- **Neither LLM recognised the datasets or showed prior knowledge of the target values.** Both labelled all 6 awareness rows as `estimate`; their guesses were far from the actual values (MAE 124.52 for ChatGPT, 186.73 for Gemini).
- **The pipeline passed every verification check:** identical split boundaries, exact reproduction of committed baseline/final RMSE, exact lag/rolling-window recalculation, deterministic record sampling and refits, and consistent RMSE files.

## 2. Evaluation design and leakage protection

- **Evaluation records:** 30 rows drawn from the Issue #1 test split (2024-04-01 to 2024-06-30, 6,279 rows), 10 per substation (A, B, C), timestamps 2024-04-07 04:00 to 2024-06-28 06:00. Selection is deterministic: `select_evaluation_records()` samples with `random_state=42` from the filtered test rows, sorted by timestamp within each substation.
- **Same records for all methods:** the baseline model, the final pipeline and both LLM predictions are scored on exactly these 30 rows (`results/llm_predictions.csv` stores a single `actual` column and one prediction column per method).
- **What the LLMs saw:** a prompt built by `build_direct_prediction_prompt()` containing 25 feature columns (`PROMPT_FEATURES`), training-period-only summary statistics, and the 30 rows with `total_energy_consumed` excluded. No test target and no `row_id → actual` mapping was included. The prompt files in `prompts/*/direct_prediction.md` document the exact text sent.
- **What the LLMs did not see:** actual targets of the 30 evaluation records, the test split targets, and any code execution or web access (instructed in the prompt).
- **Model setup:** final_model = Issue #3 final feature set (`FINAL_FEATURES`, 26 columns, `log1p` target, no capping), retrained on the training split with `make_model()` (`HistGradientBoostingRegressor(max_iter=100, early_stopping=False, random_state=42)`). Baseline = Issue #1 model from `src/baseline.py`. If `results/test_predictions.csv` from Issue #5 exists, `evaluate()` prefers it as the final-model source; it does not exist on this branch yet.
- **Dataset-awareness check:** separate prompt (`build_awareness_prompt()`) with 6 rows from the original `electricity_consumption.csv` with `total_energy_consumed` removed, plus questions about dataset recognition. Responses and assessments: `prompts/chatgpt/dataset_awareness.md`, `prompts/gemini/dataset_awareness.md`.

## 3. Direct prediction results and interpretation

### 3.1 Per-row and per-substation behaviour

| Predictor | RMSE A | RMSE B | RMSE C | Min pred | Max pred | Mean pred |
|---|---:|---:|---:|---:|---:|---:|
| Actual (30 rows) | — | — | — | 21.38 | 132.33 | 70.50 |
| Baseline model | 16.10 | 21.17 | 61.83 | 25.44 | 290.27 | 90.24 |
| Final pipeline | 7.94 | 6.10 | 6.66 | 25.14 | 134.54 | 72.09 |
| ChatGPT | 15.17 | 6.43 | 17.11 | 33.00 | 160.00 | 75.83 |
| Gemini | 6.67 | 6.24 | 5.57 | 25.80 | 136.50 | 71.29 |

### 3.2 Why the differences occur

- **Baseline (38.86) vs. final (6.94):** the baseline uses 13 raw/substation/calendar/weather features and no historical targets. The final pipeline adds `log1p`, exact-timestamp lags (1 h, 24 h, 168 h), `roll_mean_168h`, demand-response flags, and previous-hour sensor readings. On hourly consumption, lag features dominate; the same gap appears on the full test set (34.87 → 9.24).
- **ChatGPT (13.72) vs. Gemini (6.17):** both were given the same table and same 25 columns. ChatGPT's response says it started from substation-specific monthly/hourly averages, then incorporated lags, temperature-bin adjustments and calendar effects; its predictions are biased high (mean bias +5.33) with larger errors in substations A (15.17) and C (17.11). Gemini explicitly anchored on `lag_1` scaled by training-period hour-to-hour ratios, blended with `lag_24`/`lag_168`, applied temperature adjustments and smoothed one anomalous hour-13 transition for substation A; its predictions track the actuals more closely (correlation 0.984 vs 0.929; max abs error 15.90 vs 31.67), especially at substation C (5.57 vs 17.11).
- **Why LLMs are competitive here:** the prompt includes observed values from the immediately preceding hours (`lag_1`, `lag_24`, `lag_168`, `roll_mean_168h`) of the same substation, which are extremely strong predictors for hour-ahead consumption. Both LLMs received training-period averages/tables to convert those lags into a one-step forecast; they did not discover anything hidden about the test rows. This makes the task easier for an LLM than a from-scratch regression would be.
- **Interpretation caution:** 30 records is a small sample and excludes most of the test period. A 0.77 RMSE difference is not a reliable generalisation claim; the appropriate conclusion is that LLM direct prediction can be **competitive on this lag-aware small sample (Gemini) but cannot replace a validated pipeline** — ChatGPT's 13.72 is clearly worse than the final pipeline, and LLM outputs vary between runs. The final pipeline is reproducible, was selected on validation only, and is evaluated over all 6,279 test records. The 30-record RMSE of the baseline (38.86) and final (6.94) also differ from their full-test values (34.87 and 9.24), showing the subset is not a perfect miniature of the test set.

## 4. Dataset-awareness checks

Both LLMs received the same awareness prompt (`prompts/*/dataset_awareness.md`) and were asked (1) whether they recognise the four datasets and (2) to fill in `total_energy_consumed` for 6 rows with the target removed. Actual values were never sent to the models.

| LLM | Recognised the bundle? | What it claimed to recall | Row-completion MAE / RMSE | `recall` labels |
|---|---|---|---:|---|
| ChatGPT | No exact dataset ("very low"); recognised the ECCC weather format and a holiday-library pattern as likely sources | No mean, no rows, no statistics; separated schema inference from recall | 124.52 / 189.84 | 0 / 6 (all `estimate`) |
| Gemini | No ("none" for this dataset); mentioned Hydro-Québec demand-response themes only as unverified analogy | No genuine recall of origin, quirks, statistics or rows; ECCC field remarks marked inference | 186.73 / 213.07 | 0 / 6 (all `estimate`) |

Row-level comparison (actuals were hidden):

| row_id | substation / date / hour | actual | ChatGPT | Gemini |
|---|---|---:|---:|---:|
| 1 | A 2022-01-01 h0 | 60.93 | 12.5 | 145 |
| 2 | B 2022-07-15 h14 | 28.34 | 18 | 165 |
| 3 | C 2023-02-20 h8 | 522.71 | 85 | 680 |
| 4 | A 2023-09-10 h18 | 144.34 | 42 | 310 |
| 5 | B 2024-01-15 h12 | 125.31 | 32 | 295 |
| 6 | C 2024-05-01 h10 | 132.96 | 78 | 540 |

**Conclusion:** neither LLM demonstrates prior knowledge of the electricity dataset or its target values. Both honestly disclaimed dataset recognition, and their estimates are far from the actual values (ChatGPT mean estimate/actual ratio 0.36; Gemini 3.01). Therefore the direct-prediction comparison is not contaminated by memorisation of the target values.

## 5. Final-pipeline verification

All checks are implemented in `src/llm_prediction.py checks` and printed/asserted at runtime; the run used `/tmp/comp333_venv` installed from `requirements.txt` (pandas 3.1.2, scikit-learn 1.10.0, NumPy 2.5.5).

### 5.1 Data leakage

| Check | Result |
|---|---|
| Chronological split (Issue #1) | train 51,840 (2022-01-01 00:00 → 2023-12-31 23:00), validation 6,486 (2024-01-01 00:00 → 2024-03-31 23:00), test 6,279 (2024-04-01 01:00 → 2024-06-30 23:00); identical for integrated and transformed data |
| `lag_1` = target(t − 1 h) | 63,543 non-missing rows: match 1.0000; fraction equal to target(t) = 0.0000 |
| `lag_24` = target(t − 24 h) | 64,521 non-missing rows: match 1.0000; equal to target(t) = 0.0000 |
| `lag_168` = target(t − 168 h) | 64,071 non-missing rows: match 1.0000; equal to target(t) = 0.0000 |
| `roll_mean_168h` = mean target over [t − 168 h, t) | 500/500 sampled rows (rtol 1e-9) |
| Final feature set excludes target | `total_energy_consumed` not in `FINAL_FEATURES` (26 columns) |
| LLM prompt excludes target | `total_energy_consumed` not in `PROMPT_FEATURES` (25 columns); prompt contains training-period statistics only |
| Cleaning and transformations fit on training only | `cleaning.clean_data()` → `fit_cleaner(train)`; `transformation` decisions use validation RMSE only (`src/cleaning.py`, `src/transformation.py`) |

### 5.2 Reproducibility

- Repeated calls to `select_evaluation_records()` return the identical 30 rows (seed 42; 10 per substation A/B/C, test split only).
- Refitting the baseline with the same seed produces bit-identical predictions (`np.array_equal` = True).
- In the pinned environment the committed values are reproduced exactly:

| Quantity | Recomputed | Committed | Difference |
|---|---:|---:|---:|
| Issue #1 baseline, validation | 107.2291 | 107.2291 (`results/baseline.csv`) | +0.00e+00 |
| Issue #1 baseline, test | 34.8655 | 34.8655 | +0.00e+00 |
| Issue #3 final pipeline, validation | 19.0262 | 19.0262 (`results/transformation.csv`) | +0.00e+00 |
| Issue #3 final pipeline, test | 9.2410 | 9.2410 | +0.00e+00 |

Note: the Issue #1 comparison report mentioned a discrepancy between local and Colab runs (scikit-learn 1.8.0 / pandas 2.2.3 vs the pinned environment). Re-running with `requirements.txt` reproduces the committed numbers exactly, so the discrepancy is consistent with library-version differences and is not a pipeline defect. All later stages should use the pinned environment.

### 5.3 Calculation accuracy

- `rmse()` (scikit-learn based) vs manual `sqrt(mean((y − p)^2))` on the baseline test predictions: 34.8654603722 vs 34.8654603722, difference 0.00e+00.
- Recomputing RMSE for all four predictors from `results/llm_predictions.csv` matches `results/llm_comparison.csv` within the asserted rounding tolerance (difference < 5e-4; the CSV stores predictions to 3 decimals, so ChatGPT recomputes to 13.7159 vs 13.7160): ChatGPT 13.7160, Gemini 6.1746, baseline_model 38.8619, final_model 6.9423.
- `results/llm_comparison.csv` records `evaluation_records = 30` for all four rows.

### 5.4 Check summary

| Section | Check | Outcome |
|---|---|---|
| 1 | Split sizes/boundaries | Pass |
| 2 | Reproduce Issue #1 baseline (val/test) | Pass (diff 0) |
| 3 | Reproduce Issue #3 final pipeline (val/test) | Pass (diff 0) |
| 4 | RMSE formula | Pass |
| 5 | Target-leakage checks (lags, rolling mean, feature/prompt columns) | Pass |
| 6 | Determinism/reproducibility (records, baseline refit) | Pass |
| 7 | Saved result files cross-check | Pass |

## 6. Review of recommendations, validation methods and human decisions across stages

| Stage | LLM recommendations (ChatGPT / Gemini) | Validation performed | Human decision (evidence) |
|---|---|---|---|
| **#1 Integration & baseline** | Both: left joins on electricity, chronological split, HistGradientBoostingRegressor. ChatGPT: fixed EST weather alignment, 42 columns, preserve both holiday flags. Gemini: UTC alignment, 79 columns, explicit conflict audit. | Both implementations executed on the real data; Gemini's zero-unmatched assertion failed on 6 ambiguous DST timestamps and was corrected for comparison; holiday conflicts independently reproduced (216 records on 2022-01-03, 2022-12-26, 2023-01-02); baselines measured on the same splits. | Kept ChatGPT 42-column integration and baseline (validation 107.23 vs Gemini 123.13 in the comparison environment; official local baseline 107.2291 val / 34.8655 test). Gemini's lower test RMSE (32.82) was **not** used for selection — no tuning on test. Retained the 6 unmatched weather records with documented cause. |
| **#2 Cleaning** | Both: training-only statistics, investigate outliers, preserve splits and targets. Gemini: interpolation/forward-fill for weather, zero consumption as possible dropout, fit/transform function structure. | Cleaning implemented with training-fitted monthly medians; all 64,605 records preserved; outliers inspected with training-only per-substation IQR (train 1,549 / val 2 / test 0) and targets kept; missing values in retained weather columns resolved; `weather_precipitation` and `Unnamed: 0` dropped; both holiday flags retained; evaluation vs same baseline. | Monthly training medians chosen over interpolation/forward-fill to avoid look-ahead leakage; zeros not treated as dropouts (not established); Gemini's fit/transform structure adopted. Cleaning alone: validation 106.2101 (−1.02), test 32.1017 (−2.76). |
| **#3 Transformation** | Both independently proposed the core: `log1p` target, exact-timestamp lags (1 h, 24 h, 168 h), causal rolling means. ChatGPT added previous-hour sensor readings and training-spike capping, current-hour event flags optional; Gemini added same-hour sensors, scaling, frequency encoding, cyclical recomputation. | ChatGPT's pipeline run unchanged reproduced its CSV exactly; Gemini's crashed on a signature mismatch and was fixed with 2 lines in a copy; every idea re-tested one-at-a-time on the same model/split; 26,000 recomputed feature values checked for leakage (0 mismatches); current-hour event flags verified as known in advance (Hydro-Québec notifies the day before). | Adopted: `log1p` first (−19.16 val), lags 1/24/168, `roll_mean_168h` (−0.38), current-hour challenge flags (−9.18), previous-hour sensors (−1.37). Rejected: 24 h rolling, 3 h rolling, same-hour sensors (leakage), client-count features, cyclical recomputation (+0.48), scaling (no effect for trees), one-hot substation (0.00), spike capping (+0.40 after cleaning). Made hour-ahead horizon an explicit team decision. Final: val 19.0262, test 9.2410. |
| **#4 Feature selection** (`origin/issue-4-feature-selection`, not merged into `development` at the time of writing) | ChatGPT/Gemini analyses recorded on the branch (`prompts/*/feature_selection.md`); candidate subsets validated one at a time. | `results/feature_selection.csv` on branch: dropping the meter `is_holiday` flag selected; validation 18.3565 (Δ −0.67 vs transformation), test 9.2007. Other subsets rejected on validation. | Not part of this comparison because the branch is unmerged; noted as the next improvement to the final pipeline. |
| **#5 Modeling & testing** (`origin/issue-5-ModelingTesting`, first draft only) | — | Branch contains only a draft `src/modeling.py` / `src/testing.py` with placeholder split and mock data; no merged final predictions or `results/test_predictions.csv`. | The "final model" in this report is therefore the latest validated pipeline committed on the development lineage (Issue #3 final pipeline). `evaluate()` will prefer `results/test_predictions.csv` automatically once Issue #5 is merged. |

Cross-cutting human decisions: use the chronological split from Issue #1; never tune on test; report RMSE on the original scale against the same baseline; fit all preprocessing on training only; document both LLMs' prompts and responses at every stage; run all comparisons in the pinned environment.

## 7. Advantages, limitations and lessons learned from using two LLMs

**Advantages**

- **Two independent proposals cross-check each other.** On integration, transformation and cleaning the two models converged on the core strategy (chronological split, tree model, `log1p`, 1/24/168 h lags, causal rolling means), which increases confidence in these choices.
- **Different failure modes surface through execution.** Gemini's stricter assertions exposed the 6 ambiguous DST timestamps and the holiday-conflict dates; ChatGPT's pipeline exposed the value of previous-hour sensors. Running both uncovered the unstated forecast-horizon assumption.
- **Direct prediction showed LLMs can exploit provided lag context.** With 25 columns including lag features, Gemini produced RMSE 6.17 on the 30 held-out rows, close to the trained model (6.94), while ChatGPT reached 13.72; both remained well below the baseline (38.86). This is a useful sanity check on the signal in the lag features, though it is a single small sample.
- **Dataset-awareness checks confirmed no memorisation.** Both models were honest about not recognising the datasets (all `estimate`, no fabricated statistics), supporting the validity of the LLM comparison.

**Limitations**

- **Not the same model tiers.** ChatGPT was used on a signed-in web account (model label not displayed; "Think" off); Gemini on a Pro account with mode "Auto"; exact model versions are not displayed in the UI and were not pinned. Results are single-run and may change with model updates or sampling.
- **Small evaluation sample.** 30 records (10 per substation) give a noisy RMSE; the 0.77 gap between Gemini and the final pipeline, and the 38.86 vs 34.87 baseline difference from the full test set, show the subset is not representative of all 6,279 test rows.
- **LLM predictions were hand-derived from prompt tables.** No code execution was allowed; the LLM arithmetic is plausible but unverifiable step-by-step, and the prompt's lag columns make the task much easier than a from-scratch forecast.
- **Issue #5 final model not merged.** The comparison uses the Issue #3 final pipeline; the Issue #4 feature-selection branch is also unmerged, so the "final" model is the best validated pipeline available on `development`, not necessarily the team's final submission model.
- **Reproducibility of LLM outputs.** The prompts and verbatim responses are archived, but re-running the same prompt on a web LLM does not reproduce identical numbers: this direct-prediction rerun produced ChatGPT RMSE 13.72 and Gemini 6.17, different from the earlier run. Results are single-run snapshots of the web interfaces.
- **Library versions matter.** Before the pinned environment was used, a local run with pandas 2.2.3 / scikit-learn 1.6.1 gave different baseline numbers; the pinned `requirements.txt` environment (pandas 3.1.2, scikit-learn 1.10.0) reproduces the committed values exactly.

**Lessons learned**

1. Evaluate everything on the same records and metric — the 30-row subset and full test set can rank models differently; always report sample size and avoid over-claiming from small differences.
2. Treat LLM suggestions as hypotheses: reproduce, test one change at a time on validation only, and check for leakage (same-hour sensors, interpolation, target-derived features).
3. Verify the pipeline mechanically: recompute lags and rolling windows by brute force, confirm reproducibility with fixed seeds, and cross-check saved CSV values.
4. Ask LLMs directly whether they know the dataset — their explicit "no recall" answers and near-random row guesses are useful evidence that direct predictions are not memorised targets.
5. Document the environment (pinned requirements) and the exact prompt/response pairs for reproducibility and grading.

## 8. Reproducing the results

```bash
# from the repository root, with the pinned environment
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

python src/llm_prediction.py prompts    # writes prompt files (skips existing ones unless --force)
python src/llm_prediction.py evaluate   # results/llm_predictions.csv, results/llm_comparison.csv
python src/llm_prediction.py checks     # runs all verification checks and assertions
```

Deliverables: `src/llm_prediction.py`, `results/llm_predictions.csv`, `results/llm_comparison.csv`, `results/verification.md`, `prompts/chatgpt/direct_prediction.md`, `prompts/chatgpt/dataset_awareness.md`, `prompts/gemini/direct_prediction.md`, `prompts/gemini/dataset_awareness.md`.