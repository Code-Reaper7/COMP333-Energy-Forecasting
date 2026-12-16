# Issue #2 — Data Cleaning — Gemini

## LLM
Google Gemini

## Prompt
I am working on a COMP333 Data Analytics project to predict hourly electricity consumption in Québec (`total_energy_consumed`) using chronological splits (Train: Jan 2022–Dec 2023, 51,840 rows; Val: Jan–Mar 2024, 6,486 rows; Test: Apr–Jun 2024, 6,279 rows) and evaluating with `HistGradientBoostingRegressor(random_state=42, max_iter=100, early_stopping=False, categorical_features="from_dtype")` using RMSE.

For Issue #2 (Data Cleaning), help me:
1. Handle missing values and inconsistent data types.
2. Investigate and handle missing weather measurements (153 originally vs. 162 in the updated integration).
3. Identify and remove uninformative columns using training data only.
4. Decide whether electricity consumption outliers (previously reported as 2,159) should be retained, removed, or capped given Québec winter heating demand.
5. Investigate and resolve 216 conflicting holiday indicators.
6. Check for duplicate and invalid records.

Constraints: Fit all imputation statistics and thresholds on training data only (no data leakage), do not tune on test data or modify raw CSVs, preserve original validation/test rows and targets, provide reusable pandas/NumPy/scikit-learn functions, and explain how to validate operations and report baseline vs. cleaned RMSE without inventing results before execution.

## Gemini Response
Gemini recommended a leakage-free cleaning workflow anchored on fitting all statistics, column-drop rules, and thresholds strictly on the training split while keeping evaluation records and target values intact:

1. **Missing values & data types:** Enforce explicit schema/type casting (timestamps, numeric columns, and categorical dtypes for `HistGradientBoostingRegressor`) and impute missing features using training-only statistics without dropping validation/test rows or altering `total_energy_consumed`.
2. **Missing weather measurements (153 vs. 162 discrepancy):** Audit the integration script for join-type changes, timezone/rounding alignment shifts, or station key mismatches that explain the additional missing temperatures. Impute missing weather using training-only grouped/seasonal medians (and consider forward-filling/interpolation for short consecutive gaps while avoiding look-ahead leakage).
3. **Uninformative columns:** Drop all-null columns, zero-variance/constant columns, and pure ID/index metadata columns identified strictly on the training split.
4. **Electricity consumption outliers:** **Retain** legitimate high-consumption peaks rather than blindly deleting or capping `total_energy_consumed` via IQR filters, because Québec winter cold snaps naturally drive sharp electric-heating demand. Flag/remove records only if verified as physically impossible errors (e.g., negative consumption or confirmed sensor dropouts).
5. **Conflicting holiday indicators (216 rows):** Cross-tabulate mismatches by date and official holiday name to check type encoding differences or statutory vs. observed/regional Québec holidays, then resolve deterministically using the official calendar reference as source of truth.
6. **Duplicates & invalid records:** Deduplicate only on exact full rows or true grain keys (e.g., `timestamp` + `substation`) so valid multi-substation timestamps are not lost.
7. **Reproducible architecture:** Organize code into reusable `fit_cleaner()` and `transform_data()` / `transform_with_cleaner()` functions with validation assertions for split sizes, unchanged evaluation targets, zero unintended nulls, and no leakage.
8. **RMSE reporting:** Run the exact baseline model on both raw and cleaned splits locally and report Baseline RMSE, Cleaned RMSE, and $\Delta\text{RMSE} = \text{Cleaned} - \text{Baseline}$ (negative indicates improvement). Do not estimate or invent post-cleaning scores before execution.

## Summary of Gemini Recommendations
1. Fit all imputation statistics and cleaning thresholds on training data only.
2. Consider forward-filling or interpolation for short weather gaps and monthly medians for longer gaps.
3. Investigate extreme consumption values rather than blindly deleting all IQR outliers.
4. Investigate conflicting holiday indicators using calendar and official holiday references.
5. Implement reusable `fit_cleaner()` and `transform_data()` functions.

## Human Validation and Decisions
- Accepted training-only fitting.
- Accepted reusable fit and transform functions.
- Accepted seasonal monthly median imputation.
- Avoided linear interpolation because of possible look-ahead leakage.
- Retained consumption outliers pending verification.
- Retained both holiday indicators pending confirmation of their definitions.
- Preserved all 64,605 records and original evaluation targets.

## Final Results
| Split | Baseline RMSE | Cleaning RMSE | Delta |
|---|---:|---:|---:|
| Validation | 107.229058 | 106.210103 | -1.018955 |
| Test | 34.865460 | 32.101690 | -2.763770 |

Validation improvement: 0.95%.  
Test improvement: 7.93%.

The selected cleaning pipeline was implemented in `src/cleaning.py` and executed successfully.