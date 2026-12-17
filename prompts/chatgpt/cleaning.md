# Issue #2 — Data Cleaning — ChatGPT

## LLM
OpenAI ChatGPT

## Prompt

Clean the integrated dataset to improve data quality
and measure the impact of data cleaning on electricity
consumption prediction performance.

Investigate missing weather measurements, inconsistent
data types, uninformative columns, electricity consumption
outliers, holiday conflicts, duplicate records and invalid
values.

Prevent data leakage by calculating imputation values and
cleaning thresholds using training data only. Retrain the
baseline regression model and compare RMSE.

## ChatGPT Recommendations

- Impute missing weather using training-only statistics.
- Use monthly medians to preserve seasonal weather patterns.
- Remove completely missing weather columns.
- Investigate outliers separately for each substation using IQR.
- Do not automatically remove high consumption values.
- Validate conflicting holiday indicators.
- Preserve the original target values and evaluation records.
- Reuse the baseline model and chronological splits.

See src/cleaning.py for the generated implementation.

## Validation and Cleaning Decisions

The following decisions were implemented and tested:

- Preserved all 64,605 records.
- Found zero duplicate records and duplicate keys.
- Removed weather_precipitation and Unnamed: 0.
- Resolved missing values in retained weather columns.
- Retained sparse challenge and holiday text fields.
- Investigated consumption outliers using training-only
  substation-specific IQR thresholds.
- Retained consumption values because measurement errors
  were not conclusively established.
- Retained both holiday indicators because their differing
  definitions have not been conclusively verified.

## Comparison with Gemini

Both LLMs recommended training-only cleaning statistics,
outlier investigation and preserving the evaluation splits.

Gemini suggested interpolation and forward-filling for weather.
Monthly training medians were selected instead to avoid
potential look-ahead leakage from interpolation.

Gemini suggested treating zero consumption as a possible
sensor dropout. This was not implemented because zero
consumption alone does not establish a measurement error.

Gemini's fit/transform function structure was adopted.

## Discrepancies

The updated integration reported 162 missing temperatures
instead of the original 153.

The training-derived IQR thresholds identified:

- Training: 1,549 outliers
- Validation: 2 outliers
- Testing: 0 outliers

These counts differ from the originally reported 2,159.

## Evaluation Results

| Split | Baseline RMSE | Cleaning RMSE | Delta |
|---|---:|---:|---:|
| Validation | 107.229058 | 106.210103 | -1.018955 |
| Test | 34.865460 | 32.101690 | -2.763770 |

Validation improvement: 0.95%.
Test improvement: 7.93%.

The cleaning script executed successfully against the
actual datasets.

The locally reproduced baseline differs slightly from the
original Colab baseline. Both models were evaluated locally
for a fair comparison.

## Deliverables

- src/cleaning.py
- results/cleaning.csv