
# COMP333 — Energy Forecasting

## 1. Project Overview

This project develops an LLM-assisted data science pipeline to predict hourly electricity consumption in Québec using historical electricity consumption, weather, calendar, and holiday data.

The objective is to evaluate how data integration, cleaning, transformation, feature selection, and model selection improve prediction performance. ChatGPT and Google Gemini are used throughout the pipeline to generate recommendations, compare approaches, and support human-validated implementation decisions.

## 2. Course Information

- **Course:** COMP 333 — Data Analytics
- **University:** Concordia University
- **Semester:** Fall 2026
- **Prediction task:** Regression
- **Target variable:** `total_energy_consumed`
- **Primary evaluation metric:** Root Mean Squared Error (RMSE)

## 3. Team Members

- Farhan Ali Khan
- Bashar Eid
- Muiz Madadi
- Arash Shafiee
- Ali Sher
- Shouzhu Zhang

## 4. Large Language Models

Two LLMs were used throughout the project:

- **OpenAI ChatGPT:** GPT-6.2, GPT-6.3 Astra, and other ChatGPT sessions as documented in the individual interaction logs.
- **Google Gemini:** Gemini web application, including Auto mode where recorded.

Exact model versions were not displayed or independently verified for every session. Individual prompt files document the available session information.

LLM recommendations were reviewed, tested, and evaluated before being adopted into the final pipeline.

## 5. Datasets

The project combines four datasets covering January 2022 to June 2024.

| Dataset | Records | Columns |
|---|---:|---:|
| Hydro-Québec electricity consumption | 64,605 | 30 |
| Montréal weather | 21,888 | 31 |
| Québec calendar | 912 | 8 |
| Québec holidays | 20 | 7 |

The electricity dataset contains observations from three substations: A, B, and C.

The integrated dataset contains 64,605 records and 42 columns before subsequent cleaning and transformation.

## 6. Chronological Data Splits

To preserve the temporal structure of the dataset, chronological rather than randomized splits were used.

| Partition | Period | Records |
|---|---|---:|
| Training | January 2022 – December 2023 | 51,840 |
| Validation | January 2024 – March 2024 | 6,486 |
| Testing | April 2024 – June 2024 | 6,279 |
| Total | January 2022 – June 2024 | 64,605 |

Preprocessing statistics are fitted on training data, and model selection decisions use validation RMSE.

## 7. Data Science Pipeline

| Issue | Stage | Implementation |
|---|---|---|
| #1 | Data integration and baseline | `src/integration.py`, `src/baseline.py` |
| #2 | Data cleaning | `src/cleaning.py` |
| #3 | Data transformation | `src/transformation.py` |
| #4 | Feature selection | `src/feature_selection.py` |
| #5 | Modeling and testing | `src/modeling.py`, `src/testing.py` |
| #6 | Direct LLM prediction and verification | `src/llm_prediction.py` |

### Issue #1 — Data Integration and Baseline

Integrated the four original datasets using validated joins, investigated daylight-saving time alignment, preserved all electricity consumption records, and established a baseline HistGradientBoostingRegressor.

### Issue #2 — Data Cleaning

Investigated missing values, duplicate records, inconsistent holiday indicators, invalid weather measurements, and extreme consumption values.

Applied training-fitted weather imputation while preserving the original evaluation records and target values.

### Issue #3 — Data Transformation

Evaluated target transformations, historical consumption lags, rolling averages, calendar encodings, event indicators, and previous-hour sensor measurements.

Transformation decisions were based on validation RMSE.

### Issue #4 — Feature Selection

Evaluated feature importance, correlation, redundancy, and predictor availability at forecast time.

Selected 21 predictors and excluded observed same-hour weather measurements to establish a more realistic one-hour-ahead forecasting setup.

### Issue #5 — Modeling and Testing

Evaluated 24 model candidates, including linear regression, regularized regression, random forests, gradient boosting, and histogram-based gradient boosting.

The Issue #4 HistGradientBoostingRegressor achieved the lowest validation RMSE and was retained as the final model.

### Issue #6 — Direct LLM Prediction and Verification

Compared direct predictions from ChatGPT and Gemini against the baseline and final trained model on a shared 30-record held-out subset.

Conducted dataset-awareness checks, RMSE verification, reproducibility checks, and target-leakage audits.

## 8. Data Preparation Improvement Table

Lower RMSE indicates better prediction performance. Negative delta represents an improvement over the baseline.

| Data Preparation Stage | Baseline Test RMSE | New Test RMSE | Delta (New − Baseline) |
|---|---:|---:|---:|
| Baseline | 34.865460 | 34.865460 | 0.000000 |
| Data cleaning | 34.865460 | 32.101690 | -2.763770 |
| Data transformation | 34.865460 | 9.241027 | -25.624433 |
| Feature selection | 34.865460 | 9.200685 | -25.664775 |
| Final modeling and testing | 34.865460 | 9.200685 | -25.664775 |

### Validation and Test Results

| Stage | Validation RMSE | Test RMSE |
|---|---:|---:|
| Baseline | 107.229058 | 34.865460 |
| Cleaning | 106.210103 | 32.101690 |
| Transformation | 19.026203 | 9.241027 |
| Feature selection | 18.356529 | 9.200685 |
| Final model | 18.356529 | 9.200685 |

The final trained model reduced test RMSE by **73.61%** compared with the original baseline.

## 9. Final Model Evaluation

The selected model is a HistGradientBoostingRegressor using 21 predictors and a log1p target transformation.

Predictions are converted back to the original electricity consumption scale before evaluation.

| Metric | Result |
|---|---:|
| Validation RMSE | 18.356529 |
| Test RMSE | 9.200685 |
| Test MAE | 6.865740 |
| Test MAPE | 10.4942% |
| Test R² | 0.957579 |
| Improvement over baseline | 73.61% |

### Performance by Substation

| Substation | RMSE | MAE | R² |
|---|---:|---:|---:|
| A | 8.116509 | 6.104074 | 0.892800 |
| B | 7.264428 | 5.507913 | 0.826352 |
| C | 11.632204 | 8.985234 | 0.934643 |

## 10. Direct LLM Prediction Comparison

The following models were evaluated using the same randomly selected 30 held-out test records, with a fixed random seed of 42.

| Model | Evaluation Records | RMSE | MAE |
|---|---:|---:|---:|
| Baseline model | 30 | 38.8619 | 24.9084 |
| Final trained model | 30 | 6.7860 | 5.1644 |
| ChatGPT | 30 | 13.7160 | 10.5804 |
| Gemini | 30 | 6.1746 | 4.7436 |

Gemini achieved the lowest RMSE on this small evaluation subset. However, this does not demonstrate superior performance across the complete test dataset.

The LLMs received training-period aggregate statistics instead of the complete labeled training dataset. Their inputs also included observed same-hour weather measurements, unlike the final trained model.

Consequently, this is a matched-record comparison rather than an identical-feature or full-test experiment.

## 11. Dataset-Awareness Assessment

Both LLMs were asked whether they recognized the dataset and attempted to estimate six withheld electricity consumption values.

| LLM | Records | Claimed Recall | RMSE | MAE |
|---|---:|---:|---:|---:|
| ChatGPT | 6 | 0 | 189.8440 | 124.5156 |
| Gemini | 6 | 0 | 213.0734 | 186.7344 |

The experiment found no evidence that either LLM memorized the exact target values. However, the limited sample cannot rule out prior training-data exposure.

## 12. LLM Comparison and Human Judgment

ChatGPT and Gemini contributed recommendations throughout the pipeline, including:

- Data integration strategies and validation checks.
- Missing-value handling and outlier analysis.
- Historical lag features and rolling averages.
- Feature selection methods.
- Regression model selection and evaluation.
- Direct predictions and dataset-awareness assessments.

Recommendations were accepted, modified, or rejected based on experimental results, implementation compatibility, and forecasting constraints.

The original prompts, responses, comparisons, limitations, and experimental revisions are documented in the `prompts/` and `results/` directories.

## 13. Repository Structure

```text
COMP333-Energy-Forecasting/
├── data/
│   ├── electricity_consumption.csv
│   ├── montreal_weather_2022_2024.csv
│   ├── quebec_calendar_2022_2024.csv
│   └── quebec_holidays_2022_2024.csv
├── src/
│   ├── integration.py
│   ├── baseline.py
│   ├── cleaning.py
│   ├── transformation.py
│   ├── feature_selection.py
│   ├── modeling.py
│   ├── testing.py
│   └── llm_prediction.py
├── prompts/
│   ├── chatgpt/
│   └── gemini/
├── notebooks/
│   └── COMP333_Final_Pipeline.ipynb
├── results/
│   ├── figures/
│   ├── issue5_initial/
│   ├── baseline.csv
│   ├── cleaning.csv
│   ├── transformation.csv
│   ├── feature_selection.csv
│   ├── selected_features.csv
│   ├── model_comparison.csv
│   ├── final_model.csv
│   ├── test_predictions.csv
│   ├── substation_errors.csv
│   ├── llm_predictions.csv
│   ├── llm_comparison.csv
│   └── verification.md
├── requirements.txt
└── README.md
```

Additional experimental CSV files and Markdown comparison reports are retained as supporting evidence.

The `results/issue5_initial/` directory contains historical modeling results and does not represent the final selected model.

## 14. Reproducing the Project Locally

### Clone the repository

```bash
git clone https://github.com/Code-Reaper7/COMP333-Energy-Forecasting.git
cd COMP333-Energy-Forecasting
```

### Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

The recorded local evaluation environment uses Python 3.14.8. Dependency compatibility and numerical results may differ in other environments.

### Execute the pipeline

Run the following commands from the repository root in the specified order:

```bash
python src/integration.py
python src/baseline.py
python src/cleaning.py
python src/transformation.py
python src/feature_selection.py
python src/modeling.py
python src/testing.py
python src/llm_prediction.py
```

The final LLM evaluation script uses the saved prompt responses to reproduce the direct prediction comparison rather than generating new LLM responses.

## 15. Google Colab

The shared Google Colab notebook is available here:

[Open Google Colab Notebook](https://colab.research.google.com/drive/1Lq9TH6DRUE7Zf7VX6QXS9Zr4PKXOp9xG?usp=sharing)

A copy of the notebook is stored in the `notebooks/` directory.

## 16. Supporting Documentation

- [Integration and baseline comparison](results/integration_baseline_comparison.md)
- [Transformation comparison](results/transformation_comparison.md)
- [Final verification report](results/verification.md)
- [ChatGPT prompts and responses](prompts/chatgpt/)
- [Gemini prompts and responses](prompts/gemini/)
- [Final model results](results/final_model.csv)
- [Direct LLM comparison](results/llm_comparison.csv)
- [Final presentation](slides.pdf)

## 17. Conclusion

The project demonstrates how LLM-assisted recommendations, human validation, and systematic data preparation can improve electricity consumption prediction.

The final model achieved a test RMSE of 9.200685, representing a 73.61% reduction compared with the original baseline.

The results also demonstrate the importance of validation-based model selection, chronological data splitting, reproducible evaluation, and critically assessing LLM recommendations rather than accepting them without verification.
