"""Issue #6 — Direct LLM Prediction and Verification (COMP 333).

Direct prediction: two LLMs (ChatGPT and Gemini) are given the historical
electricity-consumption data (training period only, target included) and a
fixed sample of 30 held-out test records whose ``total_energy_consumed`` is
removed.  Each LLM returns one numeric prediction per record.  The predictions
are parsed here and scored with RMSE on exactly the same 30 records as the
Issue #1 baseline model and the final regression model.

Dataset awareness: the LLMs are asked whether they recognise the four original
datasets and to complete 6 rows whose target was removed.  That task is
qualitative; its prompts and responses live in ``prompts/*/dataset_awareness.md``.

Run from the repository root:

    python src/llm_prediction.py prompts     # (re)write the four prompt-log skeletons
    python src/llm_prediction.py evaluate    # parse responses, write results CSV files
    python src/llm_prediction.py checks      # run the verification checks (Issue #6)
    python src/llm_prediction.py             # all three steps

Inputs
    data/*.csv                         original datasets
    src/integration.py, baseline.py, cleaning.py, transformation.py
    prompts/{chatgpt,gemini}/direct_prediction.md      prompt + response log

Outputs
    prompts/{chatgpt,gemini}/{direct_prediction,dataset_awareness}.md
    results/llm_predictions.csv        the 30 evaluation records, actual vs predictions
    results/llm_comparison.csv         RMSE of baseline, final model, ChatGPT, Gemini
"""

from __future__ import annotations

import contextlib
import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from baseline import (  # noqa: E402
    FEATURES as BASELINE_FEATURES,
    TARGET,
    make_model,
    prepare_features,
    rmse,
    split_data,
)
from cleaning import clean_data  # noqa: E402
from integration import integrate_data  # noqa: E402
import transformation as T  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SEED = 42                      # fixed seed: the evaluation records are reproducible
EVAL_PER_SUBSTATION = 10       # 3 substations x 10 = 30 held-out records
EVAL_RECORDS = EVAL_PER_SUBSTATION * 3
LLM_KEYS = ("chatgpt", "gemini")
LLM_NAMES = {"chatgpt": "ChatGPT", "gemini": "Gemini"}
PROMPT_DIR = ROOT / "prompts"
RESULTS_DIR = ROOT / "results"

# Final feature set of the Issue #3 transformation pipeline: the "final" row
# of results/transformation.csv (log1p target, no capping).  Copied here so
# that this script does not have to retrain the whole step-by-step comparison.
FINAL_FEATURES = [
    "substation", "hour", "month", "day", "day_of_week", "is_weekend",
    "is_holiday", "calendar_is_holiday", "weather_temp", "weather_humidity",
    "weather_wind_speed", "weather_dew_point", "lag_1", "lag_24", "lag_168",
    "roll_mean_168h", "challenge_flag", "pre_post_challenge_flag",
    "connected_smart_tstats_lag_1", "average_temperature_setpoint_lag_1",
    "average_inside_temperature_lag_1", "average_outside_temperature_lag_1",
    "average_relative_humidity_lag_1", "average_wind_speed_lag_1",
    "average_solar_radiance_lag_1", "average_snow_precipitation_lag_1",
]
# Columns shown to the LLMs for each record to predict (target excluded).
PROMPT_FEATURES = [c for c in FINAL_FEATURES if c != "substation"]

# Issue #5 ("Modeling and Testing") writes the final model's test predictions
# to results/test_predictions.csv.  When that file exists it is used as the
# "final_model" comparator; otherwise the Issue #3 final pipeline is retrained.
ISSUE5_PREDICTIONS = RESULTS_DIR / "test_predictions.csv"
ISSUE5_SUBSTATION_ERRORS = RESULTS_DIR / "substation_errors.csv"
ISSUE5_FINAL_MODEL = RESULTS_DIR / "final_model.csv"

# Six rows from the original electricity dataset (target withheld) used for the
# dataset-awareness "complete the row" check.
AWARENESS_ROWS = [
    ("A", "2022-01-01", 0),
    ("B", "2022-07-15", 14),
    ("C", "2023-02-20", 8),
    ("A", "2023-09-10", 18),
    ("B", "2024-01-15", 12),
    ("C", "2024-05-01", 10),
]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_pipeline():
    """Return (integrated, cleaned, transformed) datasets built by Issues #1-#3."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        integrated = integrate_data()
        cleaned = clean_data(integrated)
    transformed = T.transform(cleaned)
    assert transformed.index.equals(integrated.index)
    return integrated, cleaned, transformed


def select_evaluation_records(transformed: pd.DataFrame) -> pd.DataFrame:
    """Draw 10 test records per substation with a fixed seed (30 in total)."""
    _, _, test = split_data(transformed)
    rng = np.random.default_rng(SEED)
    picks: list[int] = []
    for substation in sorted(test["substation"].unique()):
        pool = test.index[test["substation"] == substation].to_numpy()
        picks.extend(rng.choice(pool, size=EVAL_PER_SUBSTATION, replace=False).tolist())
    records = (
        transformed.loc[picks]
        .sort_values(["timestamp_local", "substation"])
        .reset_index(drop=False)          # original row index kept as "index"
    )
    records.insert(0, "row_id", np.arange(1, len(records) + 1))
    return records


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _cell(value, digits: int = 2) -> str:
    if value is None:
        return "NA"
    if isinstance(value, str):
        return value
    try:
        if pd.isna(value):
            return "NA"
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{float(value):.{digits}f}"


def md_table(frame: pd.DataFrame) -> str:
    columns = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(columns) + " |",
             "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(_cell(v) for v in row) + " |")
    return "\n".join(lines)


def history_tables(train: pd.DataFrame) -> dict[str, str]:
    """Summary tables computed from the training period only (no test rows)."""
    summary = (
        train.groupby("substation")[TARGET]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .round(2)
        .reset_index()
    )
    by_hour = (
        train.pivot_table(index="hour", columns="substation", values=TARGET, aggfunc="mean")
        .round(2).reset_index()
    )
    by_month = (
        train.pivot_table(index="month", columns="substation", values=TARGET, aggfunc="mean")
        .round(2).reset_index()
    )
    bins = [-np.inf, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, np.inf]
    labels = ["< -20", "-20..-15", "-15..-10", "-10..-5", "-5..0", "0..5",
              "5..10", "10..15", "15..20", "20..25", ">= 25"]
    band = pd.cut(train["weather_temp"], bins=bins, labels=labels)
    by_temp = (
        train.assign(temp_band=band)
        .pivot_table(index="temp_band", columns="substation", values=TARGET,
                     aggfunc="mean", observed=False)
        .round(2).reset_index()
    )
    return {
        "summary": md_table(summary),
        "by_hour": md_table(by_hour),
        "by_month": md_table(by_month),
        "by_temp": md_table(by_temp),
    }


def evaluation_view(records: pd.DataFrame) -> pd.DataFrame:
    """Compact table shown to the LLMs (target column excluded)."""
    view = records[["row_id", "substation", "timestamp_local", *PROMPT_FEATURES]].copy()
    view["timestamp_local"] = pd.to_datetime(view["timestamp_local"]).dt.strftime("%Y-%m-%d %H:%M")
    return view


def build_direct_prediction_prompt(records: pd.DataFrame, train: pd.DataFrame) -> str:
    tables = history_tables(train)
    records_csv = evaluation_view(records).to_csv(index=False, na_rep="NA", float_format="%.2f")

    column_table = "\n".join([
        "| column | meaning |",
        "|---|---|",
        "| row_id | identifier 1..30 |",
        "| substation | A, B or C |",
        "| timestamp_local | local timestamp of the hour being predicted |",
        "| hour | hour of day (0-23) |",
        "| month | month of year (1-12) |",
        "| day | day of month |",
        "| day_of_week | 1 = Sunday, 2 = Monday, ..., 7 = Saturday |",
        "| is_weekend | 1 if Saturday or Sunday, else 0 |",
        "| is_holiday | holiday flag from the electricity dataset (0/1) |",
        "| calendar_is_holiday | holiday flag from the separate Quebec calendar dataset (0/1); the two flags disagree on 216 rows |",
        "| weather_temp | air temperature at Montreal-Trudeau airport, degrees C |",
        "| weather_humidity | relative humidity, % |",
        "| weather_wind_speed | wind speed, km/h |",
        "| weather_dew_point | dew point temperature, degrees C |",
        "| lag_1 | actual total_energy_consumed at the same substation at hour t-1 |",
        "| lag_24 | actual total_energy_consumed at the same substation at hour t-24 |",
        "| lag_168 | actual total_energy_consumed at the same substation at hour t-168 (7 days earlier) |",
        "| roll_mean_168h | mean total_energy_consumed over the 168 hours before t (excludes hour t) |",
        "| challenge_flag | 1 if hour t is a demand-response challenge event (announced in advance), else 0 |",
        "| pre_post_challenge_flag | 1 if hour t is adjacent to a challenge event, else 0 |",
        "| connected_smart_tstats_lag_1 | number of connected smart thermostats at hour t-1 |",
        "| average_temperature_setpoint_lag_1 | mean thermostat set-point at hour t-1, degrees C |",
        "| average_inside_temperature_lag_1 | mean indoor temperature at hour t-1, degrees C |",
        "| average_outside_temperature_lag_1 | mean outdoor temperature at hour t-1, degrees C |",
        "| average_relative_humidity_lag_1 | mean relative humidity at hour t-1, % |",
        "| average_wind_speed_lag_1 | mean wind speed at hour t-1, km/h |",
        "| average_solar_radiance_lag_1 | mean solar radiance at hour t-1 |",
        "| average_snow_precipitation_lag_1 | mean snow precipitation at hour t-1 |",
    ])

    prompt = f"""You are taking part in a COMP 333 (Data Analytics) group project at Concordia University. The project predicts hourly electricity consumption (`total_energy_consumed`) for three substations (A, B, C) in Quebec from historical electricity-consumption, weather, calendar and holiday data covering January 2022 to June 2024.

Our regression pipeline (data cleaning, feature engineering and a gradient-boosting regressor) is evaluated on a chronological held-out test period: 1 April 2024 to 30 June 2024 (6,279 hourly records). As an independent check we ask you to make DIRECT PREDICTIONS for a fixed sample of 30 records from that test period, using only the information in this message.

IMPORTANT RULES
1. The true target values of the 30 records are withheld and must stay hidden. They are not present anywhere in this message. Do not claim to know them from the original dataset; give your best numeric estimate for every row.
2. Use only the information in this message (no web browsing, no code execution, no external files).
3. Return one CSV block with exactly 30 data rows, as specified at the end.

DATA
- The full electricity dataset has 64,605 hourly records = 3 substations x 912 days. Some hours are missing from the dataset (hour 0 is absent throughout the test period, so lag_1 is missing for every hour 1).
- Target: `total_energy_consumed` (same unit throughout). Training-period mean by substation: A = 116.84, B = 99.37, C = 254.63.
- All statistics below are computed on the training period only (1 Jan 2022 - 31 Dec 2023, 51,840 records).
- NA in the table means the value is missing.
- Cyclical sin/cos encodings used by our model are omitted here: they are deterministic functions of hour, day_of_week and month.

COLUMNS OF THE PREDICTION TABLE
{column_table}

HISTORICAL PATTERNS (training period only)
### 1. Target summary by substation
{tables["summary"]}

### 2. Mean total_energy_consumed by hour of day
{tables["by_hour"]}

### 3. Mean total_energy_consumed by month
{tables["by_month"]}

### 4. Mean total_energy_consumed by outside-temperature bin (degrees C)
{tables["by_temp"]}

RECORDS TO PREDICT (30 held-out test records; the total_energy_consumed column is intentionally absent)
```csv
{records_csv}```

OUTPUT FORMAT
Return a single CSV code block with a header line and exactly 30 data rows in the same row_id order:
```csv
row_id,prediction
1,...
```
- `prediction` = your predicted `total_energy_consumed` for that row (same unit as the data), at most two decimal places.
- Do not omit rows and do not add other columns.
After the CSV block you may add a brief (max 10 lines) explanation of your approach and main assumptions."""
    return prompt


def build_awareness_prompt(raw_electricity: pd.DataFrame) -> str:
    """Prompt for the dataset-awareness check (description + 6 truncated rows)."""
    e = raw_electricity.copy()
    e = e.drop(columns=[c for c in ["Unnamed: 0", TARGET] if c in e.columns])
    rows = []
    for i, (sub, date, hour) in enumerate(AWARENESS_ROWS, start=1):
        hit = e[(e["substation"] == sub) & (e["date"] == date) & (e["hour"] == hour)]
        if len(hit) != 1:
            raise ValueError(f"awareness row {sub} {date} {hour} not found exactly once")
        row = hit.iloc[0].to_dict()
        row = {"row_id": i, **row}
        rows.append(row)
    rows_df = pd.DataFrame(rows)
    rows_csv = rows_df.to_csv(index=False, na_rep="NA", float_format="%.2f")
    columns = ", ".join(e.columns)

    prompt = f"""Two short questions for a COMP 333 (Data Analytics) project at Concordia University. Answer from your own knowledge only (no web browsing, no tools).

PART 1 - Dataset awareness
Our project uses four original CSV datasets covering Quebec, January 2022 to June 2024:
1. `electricity_consumption.csv` - 64,605 rows x 30 columns. Hourly electricity consumption for three substations (A, B, C). Columns: {columns}.
2. `montreal_weather_2022_2024.csv` - 21,888 rows x 31 columns. Hourly weather observations, station "MONTREAL INTL A", Climate ID 7025251 (Environment and Climate Change Canada format). Columns: Longitude (x), Latitude (y), Station Name, Climate ID, Date/Time (LST), Year, Month, Day, Time (LST), Flag, Temp (C), Temp Flag, Dew Point Temp (C), Dew Point Temp Flag, Rel Hum (%), Rel Hum Flag, Precip. Amount (mm), Precip. Amount Flag, Wind Dir (10s deg), Wind Dir Flag, Wind Spd (km/h), Wind Spd Flag, Visibility (km), Visibility Flag, Stn Press (kPa), Stn Press Flag, Hmdx, Hmdx Flag, Wind Chill, Wind Chill Flag, Weather.
3. `quebec_calendar_2022_2024.csv` - 912 rows x 8 columns: date, year, month, day, day_of_week, is_weekend, holiday_name, is_holiday.
4. `quebec_holidays_2022_2024.csv` - 20 rows x 7 columns: date, holiday_name, local_name, country_code, global, counties, holiday_types.

Questions:
(a) Do you recognise any of these datasets, or the source they come from (for example a Kaggle dataset, a competition, a paper or a course)? If yes, name the source and say how confident you are.
(b) What exactly do you recall about them: origin, how the data were collected, known quirks, published statistics (for example the mean of total_energy_consumed), or specific rows or values?
(c) Which parts of your answer are genuine recall and which are inference from the column names?
If you do not recognise the datasets, say so plainly.

PART 2 - Row completion
Below are 6 rows copied verbatim from `electricity_consumption.csv`, with the `total_energy_consumed` column removed. For each row, fill in the missing value.

```csv
{rows_csv}```

Return a CSV code block with the following format (6 data rows):
```csv
row_id,total_energy_consumed,recall_or_estimate
1,...
```
Use `recall` only if you actually recognise the exact record and believe you remember its true value from the dataset; otherwise use `estimate` and give your best guess. Do not invent certainty."""
    return prompt


# ---------------------------------------------------------------------------
# Prompt-log skeleton files
# ---------------------------------------------------------------------------

DIRECT_HEADER = """# {name} — Issue #6: Direct LLM Prediction

## Session information

- **Course:** COMP 333, Concordia University
- **Project:** Electricity Consumption Prediction in Québec
- **Issue:** #6 — Direct LLM Prediction and Verification
- **Branch:** `issue-6-llm-prediction`
- **LLM:** {name}
- **Model / version:** {model}
- **Date:** {date}
- **Target:** `total_energy_consumed`
- **Metric:** RMSE on the original consumption scale
- **Evaluation records:** 30 held-out test records (10 per substation) drawn with seed {seed} from the Issue #1 test split (2024-04-01 to 2024-06-30, 6,279 records)

This log records the exact prompt sent to {name} and its response. The response is
preserved verbatim; validation notes added afterwards are clearly separated.

## 1. Prompt sent (verbatim)

~~~text
{prompt}
~~~

## 2. Response (verbatim)

{response}

## 3. Validation notes (added after the response)

{notes}
"""

AWARENESS_HEADER = """# {name} — Issue #6: Dataset-Awareness Check

## Session information

- **Course:** COMP 333, Concordia University
- **Project:** Electricity Consumption Prediction in Québec
- **Issue:** #6 — Direct LLM Prediction and Verification
- **Branch:** `issue-6-llm-prediction`
- **LLM:** {name}
- **Model / version:** {model}
- **Date:** {date}
- **Purpose:** check whether the LLM shows prior knowledge of the four original datasets and can complete selected rows whose target was removed

The prompt asks the LLM to (1) say whether it recognises the datasets and what it recalls about them and (2) fill in `total_energy_consumed` for 6 rows taken verbatim from `electricity_consumption.csv` with the target column removed.

## 1. Prompt sent (verbatim)

~~~text
{prompt}
~~~

## 2. Response (verbatim)

{response}

## 3. Assessment (after the response)

{notes}
"""

PLACEHOLDER_RESPONSE = "> _Paste the full response here, unedited._"
PLACEHOLDER_NOTES = "- _To be completed after the response is parsed and checked._"


def write_prompt_skeletons(force: bool = False) -> None:
    """Create the four prompt-log files; existing files are never overwritten
    unless force=True, so collected responses cannot be lost."""
    _, _, transformed = load_pipeline()
    records = select_evaluation_records(transformed)
    train, _, _ = split_data(transformed)
    direct_prompt = build_direct_prediction_prompt(records, train)

    raw_electricity = pd.read_csv(ROOT / "data" / "electricity_consumption.csv", dtype={"date": str})
    awareness_prompt = build_awareness_prompt(raw_electricity)

    for key in LLM_KEYS:
        name = LLM_NAMES[key]
        folder = PROMPT_DIR / key
        folder.mkdir(parents=True, exist_ok=True)
        targets = [
            (folder / "direct_prediction.md", DIRECT_HEADER.format(
                name=name, model="_(record the model label shown in the interface)_",
                date="_(YYYY-MM-DD)_", seed=SEED, prompt=direct_prompt,
                response=PLACEHOLDER_RESPONSE, notes=PLACEHOLDER_NOTES)),
            (folder / "dataset_awareness.md", AWARENESS_HEADER.format(
                name=name, model="_(record the model label shown in the interface)_",
                date="_(YYYY-MM-DD)_", prompt=awareness_prompt,
                response=PLACEHOLDER_RESPONSE, notes=PLACEHOLDER_NOTES)),
        ]
        for path, text in targets:
            if path.exists() and not force:
                print(f"exists, not overwritten: {path.relative_to(ROOT)}")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            print(f"written: {path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Response parsing and scoring
# ---------------------------------------------------------------------------

_NUMBER = re.compile(r"^-?\d+(?:\.\d+)?$")


def _parse_row(response_body: str, expected: int) -> tuple[pd.Series, str]:
    """Extract (row_id, value) pairs from a CSV block or Markdown table."""
    pred_index = None
    values: dict[int, float] = {}
    for raw_line in response_body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("|"):
            cells = [c.strip().strip("*`") for c in line.strip("|").split("|")]
        elif "," in line:
            cells = [c.strip().strip("*`") for c in line.split(",")]
        else:
            continue
        if len(cells) < 2:
            continue
        if cells[0].lower() in ("row_id", "row", "id") and any("pred" in c.lower() for c in cells):
            pred_index = next(i for i, c in enumerate(cells) if "pred" in c.lower())
            continue
        if pred_index is not None and pred_index < len(cells):
            value_cell, id_cell = cells[pred_index], cells[0]
        else:
            id_cell, value_cell = cells[0], cells[1]
        if id_cell.isdigit() and _NUMBER.match(value_cell.replace(" ", "")):
            row_id = int(id_cell)
            if 1 <= row_id <= expected:
                values[row_id] = float(value_cell)
    missing = sorted(set(range(1, expected + 1)) - set(values))
    if missing:
        raise ValueError(
            f"expected {expected} predictions, parsed {len(values)}; missing row_id(s): {missing}"
        )
    return pd.Series(values).sort_index(), str(pred_index)


def read_response_section(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    marker = "## 2. Response"
    start = text.find(marker)
    if start == -1:
        raise ValueError(f"{path}: no '## 2. Response' section")
    body = text[start + len(marker):]
    end = body.find("\n## ")
    if end != -1:
        body = body[:end]
    return body


def parse_direct_predictions(path: Path, expected: int = EVAL_RECORDS) -> pd.Series:
    series, _ = _parse_row(read_response_section(path), expected)
    return series


def _fit_predict_baseline(integrated: pd.DataFrame, records_index) -> tuple[np.ndarray, dict]:
    """Issue #1 baseline: trained on the integrated training split."""
    train, val, test = split_data(integrated)
    model = make_model()
    model.fit(prepare_features(train), train[TARGET])
    subset = integrated.loc[records_index]
    return model.predict(prepare_features(subset)), {"model": model}


def _fit_predict_final(transformed: pd.DataFrame, records_index) -> tuple[np.ndarray, str, str]:
    """Final regression model used as the Issue #6 comparison baseline.

    Issue #5 ("Modeling and Testing") now provides results/test_predictions.csv
    plus results/final_model.csv and results/substation_errors.csv.  When
    test_predictions.csv exists its predictions are used for the same 30
    evaluation records, so baseline, Issue #5 final model, ChatGPT and Gemini
    are scored on exactly the same rows.  If the Issue #5 files are absent, the
    script falls back to retraining the Issue #3 final pipeline.
    """
    subset = transformed.loc[records_index]
    if ISSUE5_PREDICTIONS.exists():
        tp = pd.read_csv(ISSUE5_PREDICTIONS)
        tp["timestamp_local"] = pd.to_datetime(tp["timestamp_local"])
        merged = subset[["substation", "timestamp_local"]].merge(
            tp[["substation", "timestamp_local", "predicted"]],
            on=["substation", "timestamp_local"], how="left", validate="one_to_one",
        )
        if merged["predicted"].isna().any():
            raise ValueError("Issue #5 test_predictions.csv does not cover every evaluation record")
        model_name = "Issue #5 final model"
        if ISSUE5_FINAL_MODEL.exists():
            fm = pd.read_csv(ISSUE5_FINAL_MODEL)
            if len(fm) and "name" in fm.columns:
                model_name = f"Issue #5 final model ({fm.iloc[0]['name']})"
        return (
            merged["predicted"].to_numpy(),
            "results/test_predictions.csv (Issue #5)",
            f"{model_name} — test predictions supplied by Issue #5; full-test RMSE in results/final_model.csv",
        )

    train, _, _ = split_data(transformed)
    model = make_model()
    model.fit(
        prepare_features(train, FINAL_FEATURES),
        T.training_target(train, log_target=True, cap=False),
    )
    pred = np.expm1(model.predict(prepare_features(subset, FINAL_FEATURES)))
    return (
        pred,
        "src/transformation.py final pipeline (Issue #3 final feature set, log1p target) retrained here",
        "final regression model on the Issue #3 prepared dataset (log1p target)",
    )


def evaluate() -> pd.DataFrame:
    integrated, _, transformed = load_pipeline()
    records = select_evaluation_records(transformed)
    records_index = records["index"].to_numpy()

    parse_info = {}
    llm_pred: dict[str, np.ndarray] = {}
    for key in LLM_KEYS:
        path = PROMPT_DIR / key / "direct_prediction.md"
        series, info = _parse_row(read_response_section(path), EVAL_RECORDS)
        llm_pred[key] = series.to_numpy(dtype=float)
        parse_info[key] = info

    baseline_pred, _ = _fit_predict_baseline(integrated, records_index)
    final_pred, final_source, final_note = _fit_predict_final(transformed, records_index)

    actual = records[TARGET].to_numpy(dtype=float)

    out = pd.DataFrame({
        "row_id": records["row_id"].to_numpy(),
        "substation": records["substation"].to_numpy(),
        "timestamp_local": pd.to_datetime(records["timestamp_local"]).dt.strftime("%Y-%m-%d %H:%M"),
        "actual": actual,
        "baseline_prediction": baseline_pred,
        "final_model_prediction": final_pred,
        "chatgpt_prediction": llm_pred["chatgpt"],
        "gemini_prediction": llm_pred["gemini"],
    })
    for key in LLM_KEYS:
        out[f"{key}_error"] = out[f"{key}_prediction"] - out["actual"]
    RESULTS_DIR.mkdir(exist_ok=True)
    out.round(3).to_csv(RESULTS_DIR / "llm_predictions.csv", index=False)

    def stats(pred):
        pred = np.asarray(pred, dtype=float)
        return rmse(actual, pred), float(np.mean(np.abs(pred - actual)))

    rows = []
    for name, pred, source, note in [
        ("baseline_model", baseline_pred,
         "Issue #1 baseline (HistGradientBoostingRegressor, 13 features), trained on the integrated training split",
         "src/baseline.py"),
        ("final_model", final_pred, final_source, final_note),
        ("chatgpt", llm_pred["chatgpt"],
         "prompts/chatgpt/direct_prediction.md",
         "direct LLM prediction, no access to test targets"),
        ("gemini", llm_pred["gemini"],
         "prompts/gemini/direct_prediction.md",
         "direct LLM prediction, no access to test targets"),
    ]:
        score, mae = stats(pred)
        rows.append({
            "model": name,
            "prediction_source": source,
            "evaluation_records": EVAL_RECORDS,
            "rmse": round(score, 4),
            "mae": round(mae, 4),
            "note": note,
        })
    comparison = pd.DataFrame(rows)
    comparison.to_csv(RESULTS_DIR / "llm_comparison.csv", index=False)

    print("\n=== Evaluation records: 30 held-out test records (seed 42) ===")
    print(comparison.to_string(index=False))
    print("\nWrote results/llm_predictions.csv and results/llm_comparison.csv")
    return comparison


# ---------------------------------------------------------------------------
# Verification checks (evidence for results/verification.md)
# ---------------------------------------------------------------------------

def checks() -> None:
    integrated, cleaned, transformed = load_pipeline()
    print("\n=== 1. Chronological split (Issue #1) ===")
    for label, df in [("integrated", integrated), ("transformed", transformed)]:
        train, val, test = split_data(df)
        t = pd.to_datetime(df["timestamp_local"])
        print(f"{label}: train={len(train)} ({train.timestamp_local.min()} to {train.timestamp_local.max()}), "
              f"val={len(val)} ({val.timestamp_local.min()} to {val.timestamp_local.max()}), "
              f"test={len(test)} ({test.timestamp_local.min()} to {test.timestamp_local.max()})")
        assert train.timestamp_local.max() < val.timestamp_local.min() <= val.timestamp_local.max() < test.timestamp_local.min()
        assert len(train) + len(val) + len(test) == len(df)
        assert len(set(train.index) & set(val.index)) == 0 and len(set(val.index) & set(test.index)) == 0

    print("\n=== 2. Reproduce Issue #1 baseline on full validation / test ===")
    btrain, bval, btest = split_data(integrated)
    bmodel = make_model()
    bmodel.fit(prepare_features(btrain), btrain[TARGET])
    bval_rmse = rmse(bval[TARGET], bmodel.predict(prepare_features(bval)))
    btest_rmse = rmse(btest[TARGET], bmodel.predict(prepare_features(btest)))
    committed = pd.read_csv(RESULTS_DIR / "baseline.csv").set_index(["stage", "split"])["rmse"]
    print(f"recomputed: validation={bval_rmse:.4f}, test={btest_rmse:.4f}")
    print(f"committed : validation={committed.iloc[0]:.4f}, test={committed.iloc[1]:.4f}")
    print(f"difference: validation={bval_rmse - committed.iloc[0]:+.2e}, test={btest_rmse - committed.iloc[1]:+.2e}")

    print("\n=== 3. Reproduce Issue #3 final pipeline on full validation / test ===")
    ftr, fval, ftest = split_data(transformed)
    fmodel = make_model()
    fmodel.fit(prepare_features(ftr, FINAL_FEATURES), T.training_target(ftr, log_target=True, cap=False))
    fval_rmse = rmse(fval[TARGET], np.expm1(fmodel.predict(prepare_features(fval, FINAL_FEATURES))))
    ftest_rmse = rmse(ftest[TARGET], np.expm1(fmodel.predict(prepare_features(ftest, FINAL_FEATURES))))
    print(f"recomputed: validation={fval_rmse:.4f}, test={ftest_rmse:.4f}")
    if (RESULTS_DIR / "transformation.csv").exists():
        tcsv = pd.read_csv(RESULTS_DIR / "transformation.csv")
        final_rows = tcsv[tcsv["step"] == "final"].set_index("split")["rmse"]
        print(f"committed : validation={final_rows['validation']:.4f}, test={final_rows['test']:.4f}")
        print(f"difference: validation={fval_rmse - final_rows['validation']:+.2e}, test={ftest_rmse - final_rows['test']:+.2e}")

    print("\n=== 3b. Issue #5 final model deliverables (results/test_predictions.csv, substation_errors.csv, final_model.csv) ===")
    if ISSUE5_PREDICTIONS.exists():
        tp = pd.read_csv(ISSUE5_PREDICTIONS)
        required = ["timestamp_local", "substation", "actual", "predicted", "error"]
        assert list(tp.columns) == required, f"unexpected test_predictions.csv columns: {list(tp.columns)}"
        assert len(tp) == len(ftest), f"test_predictions rows {len(tp)} != test split {len(ftest)}"
        tp["timestamp_local"] = pd.to_datetime(tp["timestamp_local"])
        merge_cols = ["substation", "timestamp_local"]
        check = ftest[merge_cols + [TARGET]].merge(
            tp, on=merge_cols, how="outer", indicator=True, validate="one_to_one"
        )
        assert (check["_merge"] == "both").all(), "Issue #5 test_predictions keys do not match the Issue #1 test split"
        assert np.allclose(check["actual"], check[TARGET], rtol=0, atol=1e-9), "Issue #5 actual values differ from repo test targets"
        assert np.allclose(check["error"], check["predicted"] - check["actual"], rtol=0, atol=1e-9), "Issue #5 error column mismatch"
        i5_rmse = float(np.sqrt(np.mean((check["actual"] - check["predicted"]) ** 2)))
        i5_mae = float(np.mean(np.abs(check["actual"] - check["predicted"])))
        i5_mape = float(np.mean(np.abs((check["actual"] - check["predicted"]) / check["actual"])) * 100)
        from sklearn.metrics import r2_score
        i5_r2 = float(r2_score(check["actual"], check["predicted"]))
        print(f"Issue #5 test_predictions: rows={len(tp)}, keys match test split, actuals match repo target")
        print(f"recomputed overall: RMSE={i5_rmse:.4f}, MAE={i5_mae:.4f}, MAPE={i5_mape:.4f}%, R2={i5_r2:.4f}")
        if ISSUE5_FINAL_MODEL.exists():
            fm = pd.read_csv(ISSUE5_FINAL_MODEL)
            assert len(fm) >= 1
            row = fm.iloc[0]
            print(f"final_model.csv: {row['name']} | test_rmse={row['test_rmse']:.4f} test_mae={row['test_mae']:.4f} test_mape_pct={row['test_mape_pct']:.4f} test_r2={row['test_r2']:.4f}")
            assert abs(i5_rmse - float(row["test_rmse"])) < 5e-4
            assert abs(i5_mae - float(row["test_mae"])) < 5e-4
            assert abs(i5_mape - float(row["test_mape_pct"])) < 5e-4
            assert abs(i5_r2 - float(row["test_r2"])) < 5e-4
        if ISSUE5_SUBSTATION_ERRORS.exists():
            se = pd.read_csv(ISSUE5_SUBSTATION_ERRORS).set_index("substation")
            for sub, group in check.groupby("substation"):
                rm = float(np.sqrt(np.mean((group["actual"] - group["predicted"]) ** 2)))
                ma = float(np.mean(np.abs(group["actual"] - group["predicted"])))
                mp = float(np.mean(np.abs((group["actual"] - group["predicted"]) / group["actual"])) * 100)
                r2 = float(r2_score(group["actual"], group["predicted"]))
                print(f"substation {sub}: RMSE={rm:.4f} MAE={ma:.4f} MAPE={mp:.4f}% R2={r2:.4f}")
                assert abs(rm - float(se.loc[sub, "rmse"])) < 5e-4
                assert abs(ma - float(se.loc[sub, "mae"])) < 5e-4
                assert abs(mp - float(se.loc[sub, "mape_pct"])) < 5e-4
                assert abs(r2 - float(se.loc[sub, "r2"])) < 5e-4
            print("substation_errors.csv matches recomputed per-substation metrics")
    else:
        print("results/test_predictions.csv not found — Issue #6 falls back to retraining the Issue #3 final pipeline")

    print("\n=== 4. RMSE formula / calculation check ===")
    y = btest[TARGET].to_numpy(dtype=float)
    p = bmodel.predict(prepare_features(btest))
    manual = float(np.sqrt(np.mean((y - p) ** 2)))
    print(f"sklearn-based rmse()={btest_rmse:.10f}  manual sqrt(mean((y-p)^2))={manual:.10f}  diff={btest_rmse - manual:+.2e}")

    print("\n=== 5. Target-leakage checks ===")
    t = pd.to_datetime(transformed["timestamp_local"])
    key = pd.MultiIndex.from_arrays([transformed["substation"], t])
    target_by_key = pd.Series(transformed[TARGET].to_numpy(), index=key).sort_index()
    for lag_h in (1, 24, 168):
        expected = target_by_key.reindex(
            pd.MultiIndex.from_arrays([transformed["substation"], t - pd.Timedelta(hours=lag_h)])
        ).to_numpy()
        actual_lag = transformed[f"lag_{lag_h}"].to_numpy()
        both = ~pd.isna(expected) & ~pd.isna(actual_lag)
        match = np.isclose(actual_lag[both], expected[both]).mean()
        same_hour = np.isclose(actual_lag, transformed[TARGET].to_numpy()).mean()
        print(f"lag_{lag_h}: matches target(t-{lag_h}h) on {both.sum()} non-missing rows: {match:.4f}; "
              f"fraction equal to target(t): {same_hour:.4f}")
        assert match == 1.0 and same_hour < 0.01

    sample = transformed.loc[transformed["roll_mean_168h"].notna()].index[:500]
    recomputed = []
    for idx in sample:
        sub = transformed.at[idx, "substation"]
        ts = pd.to_datetime(transformed.at[idx, "timestamp_local"])
        # mean of target over [t-168h, t) for the same substation
        window = target_by_key.loc[(sub, slice(ts - pd.Timedelta(hours=168), ts - pd.Timedelta(hours=1)))]
        recomputed.append(np.isclose(window.mean(), transformed.at[idx, "roll_mean_168h"], rtol=1e-9))
    print(f"roll_mean_168h equals mean target over [t-168h, t) on {sum(recomputed)}/{len(recomputed)} sampled rows")
    assert all(recomputed)

    print("Cleaning fit on training partition only: cleaning.clean_data -> fit_cleaner(train) [see src/cleaning.py]")
    print("Transformation decisions use validation RMSE only: keep = val_rmse < best_val_rmse [see src/transformation.py]")
    print("Feature set FINAL_FEATURES contains no target column:", TARGET not in FINAL_FEATURES)
    print("Columns shown to the LLMs:", len(PROMPT_FEATURES), "| target excluded:", TARGET not in PROMPT_FEATURES)
    assert TARGET not in PROMPT_FEATURES

    print("\n=== 6. Determinism / reproducibility ===")
    r1 = select_evaluation_records(transformed)
    r2 = select_evaluation_records(transformed)
    print("same evaluation records on repeated sampling:", r1["index"].equals(r2["index"]),
          "| rows:", len(r1), "| per substation:", r1["substation"].value_counts().to_dict())
    assert r1["index"].equals(r2["index"])
    _, _, test = split_data(transformed)
    assert set(r1["index"]).issubset(set(test.index)), "evaluation record outside test split"

    m2 = make_model()
    m2.fit(prepare_features(btrain), btrain[TARGET])
    p2 = m2.predict(prepare_features(btest))
    print("baseline refit produces bit-identical predictions:", bool(np.array_equal(p, p2)))

    print("\n=== 7. Saved result files ===")
    pred_path = RESULTS_DIR / "llm_predictions.csv"
    comp_path = RESULTS_DIR / "llm_comparison.csv"
    if pred_path.exists() and comp_path.exists():
        pred = pd.read_csv(pred_path)
        comp = pd.read_csv(comp_path).set_index("model")
        actual = pred["actual"].to_numpy()
        for key_name, col in [("chatgpt", "chatgpt_prediction"), ("gemini", "gemini_prediction"),
                              ("baseline_model", "baseline_prediction"), ("final_model", "final_model_prediction")]:
            recomputed_rmse = float(np.sqrt(np.mean((pred[col].to_numpy() - actual) ** 2)))
            print(f"{key_name}: RMSE recomputed from llm_predictions.csv = {recomputed_rmse:.4f} "
                  f"| llm_comparison.csv = {comp.loc[key_name, 'rmse']:.4f}")
            assert abs(recomputed_rmse - comp.loc[key_name, "rmse"]) < 5e-4
    else:
        print("results/llm_predictions.csv or llm_comparison.csv not found yet (run evaluate after collecting responses)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str]) -> None:
    steps = argv or ["prompts", "evaluate", "checks"]
    if "prompts" in steps:
        write_prompt_skeletons(force="--force" in steps)
    if "evaluate" in steps:
        evaluate()
    if "checks" in steps:
        checks()


if __name__ == "__main__":
    main(sys.argv[1:])