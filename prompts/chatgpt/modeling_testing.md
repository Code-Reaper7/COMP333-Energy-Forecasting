# Issue #5 — Modeling and Testing — ChatGPT

> **Final revision notice:** This document preserves the
> original Issue #5 experiment. The initial modeling
> results were superseded by the corrected implementation
> described in the Final Model Revision section below.

## LLM

OpenAI ChatGPT

## Prompt

I am working on COMP333-Energy-Forecasting. For Issue #5, develop and evaluate regression models that predict hourly electricity consumption (`total_energy_consumed`) using the prepared dataset and the selected features from Issue #4.

The project uses chronological splits:
- Training: timestamps before 2024-01-01.
- Validation: 2024-01-01 to before 2024-04-01.
- Testing: timestamps from 2024-04-01 onward.

Please recommend and help implement a reproducible modeling and testing workflow that:

1. Trains and compares at least three regression model families: Linear Regression, Random Forest Regression, and Gradient Boosting Regression.
2. Evaluates sensible hyperparameter configurations for each family.
3. Selects the final model using validation RMSE only.
4. Retrains the selected model using training plus validation data.
5. Evaluates the selected model once on the held-out test set.
6. Reports RMSE, MAE, MAPE, and R², with RMSE reported on the original electricity-consumption scale.
7. Saves model comparison results, test predictions, and final model metrics.
8. Analyzes prediction errors across the three substations.
9. Produces actual-versus-predicted and error visualizations.
10. Avoids data leakage and supports reproducible execution.

Explain the modeling choices, validation strategy, and limitations. Do not invent performance results; calculate or report metrics only after the code has been run.

## ChatGPT Recommendations

- Preserve the chronological train, validation, and test split. Do not randomly shuffle time-series observations.
- Compare multiple model families rather than assuming one algorithm will perform best.
- Use the validation set to compare configurations and select the model. Keep the test set isolated until final evaluation.
- Place missing-value imputation inside each model pipeline so imputation statistics are learned during fitting rather than calculated using the full dataset.
- Scale features for linear models; tree-based models generally do not require standardization.
- Evaluate more than one metric. Use RMSE as the primary selection metric, while also reporting MAE, MAPE, and R² to provide additional context.
- After selecting the configuration, refit it on the combined training and validation data before evaluating on the held-out test data.
- Preserve timestamps and substation identifiers alongside test predictions so errors can be inspected over time and by substation.
- Report subgroup metrics because an overall score can conceal differences in performance between substations.
- Treat the test result as an estimate of generalization, not as another tuning signal. If test performance is worse than validation, report the gap rather than tuning against the test set.

## Validation and Modeling Decisions

The following decisions are reflected in the implementation in `src/modeling.py` and `src/testing.py`:

- Used the existing chronological boundaries: training before 2024-01-01, validation from 2024-01-01 to before 2024-04-01, and testing from 2024-04-01 onward.
- Compared 23 configurations across three required model families:
  - Linear: OLS, Ridge, Lasso, and ElasticNet.
  - Random Forest Regression.
  - Gradient Boosting Regression.
- Used validation RMSE to rank the configurations and select the final model.
- Used median imputation in a scikit-learn pipeline for every candidate model. The imputer is fitted as part of the model pipeline, so its medians are learned from the training data for model comparison and from the combined training-plus-validation data for final refitting.
- Applied `StandardScaler` to linear-model pipelines. Tree-based pipelines use median imputation without feature scaling.
- Used `RANDOM_STATE = 4022` for the Random Forest and Gradient Boosting configurations.
- Retrained the selected model using training plus validation data before evaluating the test set.
- Preserved timestamp and substation metadata in `results/test_predictions.csv`.
- Calculated test metrics on the untransformed target, so RMSE and MAE remain on the original consumption scale.
- Generated substation-level metrics and figures for actual-versus-predicted time series, actual-versus-predicted scatter plots, and prediction-error distributions.

## Model Selection Results

The modeling script evaluated 23 configurations. The lowest validation RMSE was achieved by `GB_conservative`:

| Setting              |    Selected value |
| -------------------- | ----------------: |
| Model                | Gradient Boosting |
| Learning rate        |              0.05 |
| Number of estimators |               500 |
| Maximum depth        |                 3 |
| Random state         |              4022 |

| Metric | Validation result |
| ------ | ----------------: |
| RMSE   |         20.774408 |
| MAE    |         14.463138 |
| MAPE   |         9.645489% |
| R²     |          0.950279 |

The next-best configuration was `GB_conservative_subsample`, with validation RMSE 21.035675. The selected model therefore had the lowest validation RMSE among the 23 evaluated configurations.

## Final Test Results

The selected model was refitted on the combined training and validation data and evaluated on 6,279 held-out test records.

| Metric | Final test result |
| ------ | ----------------: |
| RMSE   |         48.338373 |
| MAE    |          9.803746 |
| MAPE   |        17.022465% |
| R²     |         -0.170908 |

The target was not transformed, so the reported RMSE is on the original electricity-consumption scale.

## Baseline Comparison

The supplied `baseline.csv` reports the original baseline test RMSE as 34.865460 across 6,279 records. The selected model's test RMSE is 48.338373 across the same number of records.

| Model                      | Test records | Test RMSE |
| -------------------------- | -----------: | --------: |
| Original baseline          |        6,279 | 34.865460 |
| Selected Gradient Boosting |        6,279 | 48.338373 |

The selected model's RMSE is 13.472913 higher, a 38.64% increase relative to the baseline. Since lower RMSE is better, the selected model did not outperform the original baseline on the held-out test set.

The validation RMSE (20.774408) was substantially lower than the final test RMSE (48.338373). This validation-to-test gap is an important limitation and should be reported honestly. The test set must not be used to choose a different model or adjust hyperparameters after observing this result.

## Substation Error Analysis

| Substation |      RMSE |       MAE |       MAPE |        R² |
| ---------- | --------: | --------: | ---------: | --------: |
| A          | 76.411197 | 10.147436 | 21.061055% | -8.501031 |
| B          | 31.535231 |  8.913083 | 20.368237% | -2.272344 |
| C          | 13.291091 | 10.350719 |  9.638103% |  0.914672 |

Performance differs substantially by substation. Substation C has positive R² and substantially lower RMSE, while substations A and B have negative R². These results indicate that the selected model does not perform consistently across all substations. The cause should be investigated as follow-up analysis, without using the held-out test set to retune this experiment.

## Comparison with Gemini

Gemini and ChatGPT both addressed the need for a leakage-free modeling and evaluation pipeline, with emphasis on chronological splitting, preprocessing, and consistent model comparisons.

Gemini specifically recommended:
- Using the 21 features selected by Issue #4 (`no_meter_holiday`) and supporting both local CSV loading and future integration with `load_selected_data()`.
- Maintaining chronological train, validation, and test splits using the agreed boundaries (`2024-01-01` and `2024-04-01`).
- Applying `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` through scikit-learn pipelines and `ColumnTransformer`, ensuring preprocessing is fitted only on training data.
- Evaluating all 23 models across linear regression, Random Forest, and Gradient Boosting configurations.
- Maintaining consistent target transformations across models, recommending either `log1p`/`expm1` to align with Issue #4 or raw-target modeling for apples-to-apples comparisons.
- Selecting the best model using validation RMSE and evaluating it once on the held-out test set without test-set tuning.
- Investigating unexpectedly higher training RMSE than validation RMSE by examining the different distributions and extreme demand spikes across chronological splits.
- Fixing implementation issues involving model metadata lookups, incomplete function definitions, and estimator-versus-metadata indexing.

Gemini also emphasized compatibility with the team's ongoing development by allowing the modeling scripts to operate locally before PRs #9 and #10 are merged into `dev`.

Overall, Gemini's response placed particular emphasis on dual-mode data loading, implementation robustness, and diagnosing differences between training and validation performance. These points provide useful criteria for evaluating how its recommendations compare with ChatGPT's approach.

## Discrepancies and Limitations

- Validation performance was much stronger than held-out test performance.
- The selected model's test RMSE was 38.64% higher than the original baseline RMSE.
- Substations A and B had negative R², while substation C had positive R².
- `BASELINE_RMSE` in `src/testing.py` remains `None`. Consequently, the baseline comparison is documented using `baseline.csv`, but the current `results/final_model.csv` generated by `testing.py` does not automatically include baseline RMSE or improvement percentage. These values should not be described as being generated by the current testing script unless that code is updated and rerun.
- The analysis confirms that the imputer is inside each model pipeline. It does not independently establish whether every upstream feature-selection decision in Issue #4 was made using training data only; that should be verified in the Issue #4 workflow.  

## Final Model Revision — December 18, 2026

Following the final project review, the modeling and
testing pipeline was corrected to ensure consistency
with Issues #1–4.

### Corrections Applied

- Removed dependency on the static Issue #4 fallback CSV.
- Loaded the selected features directly from the pipeline.
- Preserved the original chronological data splits.
- Included the Issue #4 HistGradientBoostingRegressor
  as the incumbent candidate.
- Evaluated 24 model candidates using validation RMSE.
- Preserved the log1p target transformation and converted
  predictions back to the original consumption scale.
- Selected the best model using validation RMSE only.
- Calculated baseline improvement automatically.

These revisions were implemented with additional
ChatGPT assistance and validated through local execution.

### Final Selected Model

| Parameter | Value |
|---|---|
| Model | HistGradientBoostingRegressor |
| Selected candidate | HGB_issue4_incumbent |
| Selected features | 21 |
| Random state | 42 |
| Training records | 51,840 |
| Validation records | 6,486 |
| Test records | 6,279 |
| Fit partition | Training only |

### Final Evaluation Results

| Metric | Result |
|---|---:|
| Validation RMSE | 18.356529 |
| Test RMSE | 9.200685 |
| Test MAE | 6.865740 |
| Test MAPE | 10.4942% |
| Test R² | 0.957579 |
| Original baseline RMSE | 34.865460 |
| RMSE improvement | 73.61% |

### Substation-Level Results

| Substation | RMSE | MAE | R² |
|---|---:|---:|---:|
| A | 8.116509 | 6.104074 | 0.892800 |
| B | 7.264428 | 5.507913 | 0.826352 |
| C | 11.632204 | 8.985234 | 0.934643 |

### Human Judgment and Final Decision

The previous GradientBoostingRegressor implementation
failed to outperform the original baseline on the test
partition.

The corrected modeling experiment included the existing
Issue #4 model as a candidate. It achieved the lowest
validation RMSE among the 24 evaluated candidates and
was therefore retained as the final model.

Modeling did not produce an improvement over the Issue #4
incumbent itself. The final model maintains its performance
while outperforming the original baseline.

The original results are preserved in
`results/issue5_initial/` for transparency.

### Final Deliverables

- `src/modeling.py`
- `src/testing.py`
- `results/model_comparison.csv`
- `results/final_model.csv`
- `results/test_predictions.csv`
- `results/substation_errors.csv`
- `results/verification.md`