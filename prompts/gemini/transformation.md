# Gemini — Issue #3: Data Transformation

| Field | Value |
|---|---|
| Model | Gemini app, free plan ("Auto"; the exact underlying model is not shown on the free plan) |
| Date | December 16, 2026 |
| How the prompt was sent | The prompt below was attached as `transformation_prompt.md`, with the message "Please answer the request in the attached file." |
| Clarifying questions | None. Gemini did not ask for the repository and wrote its code against assumed helper-function signatures. |
| Code execution | Gemini ran a syntax check only (shown verbatim in section 2); it did not run the pipeline on data and reported no RMSE values |
| Files produced | `transformation.py` (inside the response) |
| Our run of its code | Crashed unchanged; after a 2-line API fix, results are in `results/gemini_transformation_run.csv` (see `results/transformation_comparison.md`) |

## 1. Prompt (attached file)

> I'm working on a university data science project (COMP 333). We predict hourly electricity consumption (`total_energy_consumed`, regression, metric = RMSE on the original scale) for three Hydro-Québec substations (A, B, C), Jan 2022 – Jun 2024. My stage is **Data Transformation**: transform the cleaned dataset into a form suitable for machine learning and measure the effect on RMSE versus our baseline.
> 
> ## Data (one row per substation per hour, 64,605 rows, 42 columns after integration)
> Electricity (Hydro-Québec): substation, date, hour, timestamp_local, connected_clients, total_energy_consumed (target), average_temperature_setpoint, average_inside_temperature, connected_smart_tstats, average_solar_radiance, average_relative_humidity, average_snow_precipitation, average_wind_speed, average_outside_temperature, challenge_type (None / CPR / LCPR demand-response events), challenge_flag, pre_post_challenge_flag, month, day, day_of_week, month_sin/cos, day_of_week_sin/cos, hour_sin/cos, is_weekend, is_holiday, weekend_holiday.
> Weather (Environment Canada, Montréal airport, hourly): weather_temp, weather_humidity, weather_wind_speed, weather_dew_point, weather_precipitation (entirely empty).
> Calendar/holidays: calendar_year, calendar_day_of_week (text), calendar_is_weekend, calendar_is_holiday, calendar_holiday_name, official_holiday_name, official_local_name.
> 
> Facts about the data:
> - The hourly series are not complete: each substation has 353 places where one hour is missing.
> - `connected_clients` grows over time (e.g. substation A averages ~40 clients in 2022–2023 and ~52 in 2024).
> - The target is right-skewed; training data contains some extreme spikes (max 32,240 vs. median ~96 for substation A).
> - Demand-response events (challenge_flag) occur in about 0.7% of training hours and 5.5% of validation hours.
> 
> ## Fixed setup (do not change)
> Chronological split: train < 2024-01-01, validation 2024-01-01 to 2024-03-31, test ≥ 2024-04-01. Never tune on test. Any fitted parameter (scalers, encoders, statistics) must be fitted on training data only.
> 
> Baseline model (scikit-learn):
> ```python
> FEATURES = ["substation","hour","month","day","day_of_week","is_weekend","is_holiday",
>             "calendar_is_holiday","weather_temp","weather_humidity","weather_wind_speed",
>             "weather_dew_point","weather_precipitation"]
> model = HistGradientBoostingRegressor(categorical_features="from_dtype",
>             random_state=42, max_iter=100, early_stopping=False)
> # substation is cast to pd.Categorical(categories=["A","B","C"])
> ```
> Baseline RMSE: validation 107.23, test 34.87.
> 
> ## What I need
> 1. Analyze the numerical, categorical and temporal features and recommend transformations for each.
> 2. How should categorical variables (including the substation identifier) be encoded for this model?
> 3. Which time features should be extracted? Should we keep, change, or drop the existing sine/cosine encodings?
> 4. Should we add lag and rolling-average features of the target? Which lags/windows, how do we compute them correctly given the missing hours, and how do we avoid data leakage?
> 5. Should numerical features be scaled for this model? Should the target be log-transformed? If so, how do we report RMSE on the original scale?
> 6. Any other transformation you would recommend for this data.
> 7. Provide a complete, production-quality implementation of `src/transformation.py` that meets the following requirements:
> 
>    **Integration with the existing pipeline**
>    - Import and reuse the existing project code rather than redefining it: `integrate_data()` from `src/integration.py`, and `TARGET`, `FEATURES`, `split_data()`, `make_model()`, `prepare_features()` and `rmse()` from `src/baseline.py`.
>    - Accept the integrated DataFrame as input. If a `clean_data(df)` function from `src/cleaning.py` is available, apply it first; otherwise proceed with the integrated data and print which input was used.
>    - The script is executed from the repository root with `python src/transformation.py`.
> 
>    **Transformations**
>    - Implement each recommended transformation as a separate, documented function.
>    - Apply the transformations incrementally. After each step, retrain the unchanged baseline model and record its performance, so that the contribution of each transformation can be measured on its own.
>    - Retain a transformation only if it reduces validation RMSE. The test set must never be used to make any decision.
> 
>    **Data leakage prevention**
>    - Fit every learned parameter (scalers, encoders, statistics) on the training split only, and apply it unchanged to the validation and test splits.
>    - Lag and rolling features may use only values observed before the prediction time. Account for missing hours, so that each lag refers to the correct timestamp and not simply the previous row.
>    - Explain in comments why each feature is free of leakage.
> 
>    **Evaluation and output**
>    - If the target is transformed (e.g. log), invert the transformation before computing RMSE so that all scores are on the original consumption scale.
>    - For every step and for both the validation and test splits, report the number of records, the RMSE, the baseline RMSE, the difference from the baseline (negative = improvement), and the difference from the previous step.
>    - Print a summary table to the console and save it as `results/transformation.csv`, along with the final list of features used.
> 
>    **Code quality**
>    - Use a fixed random state for reproducibility; the script must run from top to bottom without errors or manual steps.
>    - Include docstrings, clear variable names and comments explaining each design decision.
> 
> Please justify each recommendation and say which ones you expect to have the biggest effect on RMSE.

## 2. Response (verbatim)

The response begins with Gemini's own code-execution trace (a first draft that failed a syntax check, then a corrected draft that passed), followed by its written answer and final script.

```python
script_code = '''"""Data transformation pipeline for COMP 333 Hydro-Québec hourly energy forecasting.

Run from the repository root:
    python src/transformation.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Ensure repository root is on sys.path when executed as `python src/transformation.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.integration import integrate_data
from src.baseline import (
    TARGET,
    FEATURES,
    split_data,
    make_model,
    prepare_features,
    rmse,
)

RANDOM_STATE = 42
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_CSV = RESULTS_DIR / "transformation.csv"
FINAL_FEATURES_TXT = RESULTS_DIR / "final_features.txt"

SUBS_CATEGORIES = ["A", "B", "C"]
TRAIN_END = "2024-01-01"
VAL_END = "2024-04-01"


def load_input_data() -> Tuple[pd.DataFrame, str]:
    """Load integrated data and apply `src.cleaning.clean_data` if available.

    Returns
    -------
    Tuple[pd.DataFrame, str]
        The dataset ready for transformation and a description of the input source.
    """
    df = integrate_data()
    try:
        from src.cleaning import clean_data  # type: ignore

        df = clean_data(df)
        source_desc = "integrated data cleaned via src.cleaning.clean_data()"
    except (ImportError, AttributeError):
        source_desc = "integrated data from src.integration.integrate_data() (src.cleaning not available)"

    print(f"[Input] Using {source_desc} (shape={df.shape}).")
    return df, source_desc


def _ensure_timestamp_and_sort(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a parsed `timestamp_local` column sorted by substation and time."""
    out = df.copy()
    if "timestamp_local" in out.columns:
        out["timestamp_local"] = pd.to_datetime(out["timestamp_local"], errors="coerce")
    elif {"date", "hour"}.issubset(out.columns):
        out["timestamp_local"] = (
            pd.to_datetime(out["date"], errors="coerce")
            + pd.to_timedelta(out["hour"].astype(int), unit="h")
        )
    else:
        raise ValueError("Dataset must contain `timestamp_local` or (`date`, `hour`) to align timestamps.")

    out = out.sort_values(["substation", "timestamp_local"]).reset_index(drop=True)
    return out


def _get_chronological_splits(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data chronologically using project boundaries without touching test during tuning.

    Uses `split_data(df)` if compatible, otherwise applies the fixed chronological split:
    - train: timestamp_local < 2024-01-01
    - validation: 2024-01-01 <= timestamp_local < 2024-04-01
    - test: timestamp_local >= 2024-04-01
    """
    ordered = _ensure_timestamp_and_sort(df)
    ts = ordered["timestamp_local"]
    train_mask = ts < pd.Timestamp(TRAIN_END)
    val_mask = (ts >= pd.Timestamp(TRAIN_END)) & (ts < pd.Timestamp(VAL_END))
    test_mask = ts >= pd.Timestamp(VAL_END)

    if train_mask.sum() > 0 and val_mask.sum() > 0:
        return (
            ordered.loc[train_mask].copy(),
            ordered.loc[val_mask].copy(),
            ordered.loc[test_mask].copy(),
        )

    splits = split_data(ordered)
    if isinstance(splits, (tuple, list)) and len(splits) == 3:
        return splits[0].copy(), splits[1].copy(), splits[2].copy()
    raise ValueError("Unable to construct train/validation/test chronological splits.")


def transform_substation_and_categoricals(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Cast `substation` to fixed ordered category and encode low-cardinality demand-response flags.

    Leakage note: Category levels for `substation` are fixed to `["A", "B", "C"]` and any
    frequency encoding for `challenge_type` is computed strictly on `train_df` and mapped onto
    `val_df` and `test_df` (unseen categories map to 0.0).
    """
    out_train, out_val, out_test = train_df.copy(), val_df.copy(), test_df.copy()
    updated_features = list(dict.fromkeys(feature_cols))

    for part in (out_train, out_val, out_test):
        if "substation" in part.columns:
            part["substation"] = pd.Categorical(
                part["substation"].astype(str), categories=SUBS_CATEGORIES, ordered=False
            )

    if "substation" not in updated_features and "substation" in out_train.columns:
        updated_features.append("substation")

    for flag_col in ("challenge_flag", "pre_post_challenge_flag"):
        if flag_col in out_train.columns:
            for part in (out_train, out_val, out_test):
                part[flag_col] = pd.to_numeric(part[flag_col], errors="coerce").fillna(0).astype(float)
            if flag_col not in updated_features:
                updated_features.append(flag_col)

    if "challenge_type" in out_train.columns:
        # Fit frequency map solely on training rows to avoid leakage from val/test event shifts.
        train_types = out_train["challenge_type"].fillna("None").astype(str)
        freq_map = train_types.value_counts(normalize=True).to_dict()
        for part in (out_train, out_val, out_test):
            part["challenge_type_freq"] = (
                part["challenge_type"].fillna("None").astype(str).map(freq_map).fillna(0.0).astype(float)
            )
        if "challenge_type_freq" not in updated_features:
            updated_features.append("challenge_type_freq")

    return out_train, out_val, out_test, updated_features


def transform_temporal_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Extract cyclical hour/day-of-week/month features and drop redundant raw calendar duplicates.

    Leakage note: Calendar attributes (`hour`, `day_of_week`, `month`, `is_weekend`) are
    deterministic functions of the known prediction timestamp `timestamp_local`; no target or
    future statistics are used.
    """
    out_train, out_val, out_test = train_df.copy(), val_df.copy(), test_df.copy()
    updated_features = list(dict.fromkeys(feature_cols))

    new_cols: List[str] = []
    for part in (out_train, out_val, out_test):
        ts = pd.to_datetime(part["timestamp_local"], errors="coerce")
        hour = pd.to_numeric(part.get("hour", ts.dt.hour), errors="coerce").fillna(ts.dt.hour)
        dow = pd.to_numeric(part.get("day_of_week", ts.dt.dayofweek), errors="coerce").fillna(ts.dt.dayofweek)
        month = pd.to_numeric(part.get("month", ts.dt.month), errors="coerce").fillna(ts.dt.month)

        part["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        part["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        part["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        part["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        part["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
        part["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

        if "is_weekend" in part.columns and "calendar_is_weekend" in part.columns:
            part["any_weekend"] = (
                (pd.to_numeric(part["is_weekend"], errors="coerce").fillna(0) > 0)
                | (pd.to_numeric(part["calendar_is_weekend"], errors="coerce").fillna(0) > 0)
            ).astype(float)
        elif "is_weekend" in part.columns:
            part["any_weekend"] = (pd.to_numeric(part["is_weekend"], errors="coerce").fillna(0) > 0).astype(float)

        if "is_holiday" in part.columns and "calendar_is_holiday" in part.columns:
            part["any_holiday"] = (
                (pd.to_numeric(part["is_holiday"], errors="coerce").fillna(0) > 0)
                | (pd.to_numeric(part["calendar_is_holiday"], errors="coerce").fillna(0) > 0)
            ).astype(float)

    for col in ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "any_weekend", "any_holiday"]:
        if col in out_train.columns and col not in new_cols:
            new_cols.append(col)

    # Drop strictly redundant columns while keeping core raw indicators unless superseded
    drop_if_present = {"calendar_is_holiday", "weather_precipitation"}
    updated_features = [c for c in updated_features if c not in drop_if_present]
    for col in new_cols:
        if col not in updated_features:
            updated_features.append(col)

    return out_train, out_val, out_test, updated_features


def transform_numerical_and_growth_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Engineer client-scaled load ratios and temperature/weather features using train-only stats.

    Leakage note: All imputation medians and scaling parameters (mean/std on `connected_clients`
    and weather variables) are computed exclusively on `train_df` and applied unchanged to
    `val_df` and `test_df`. Tree models (`HistGradientBoostingRegressor`) are invariant to
    monotonic scaling, so we use standardized `connected_clients` and weather features plus a
    client-normalized scale feature rather than distorting tree splits unnecessarily.
    """
    out_train, out_val, out_test = train_df.copy(), val_df.copy(), test_df.copy()
    updated_features = list(dict.fromkeys(feature_cols))

    weather_cols = [
        c
        for c in [
            "weather_temp",
            "weather_humidity",
            "weather_wind_speed",
            "weather_dew_point",
            "average_outside_temperature",
            "average_inside_temperature",
            "average_temperature_setpoint",
            "average_relative_humidity",
            "average_wind_speed",
            "average_solar_radiance",
            "average_snow_precipitation",
        ]
        if c in out_train.columns
    ]

    for col in weather_cols:
        train_vals = pd.to_numeric(out_train[col], errors="coerce")
        med = float(train_vals.median()) if train_vals.notna().any() else 0.0
        for part in (out_train, out_val, out_test):
            part[col] = pd.to_numeric(part[col], errors="coerce").fillna(med)
        if col not in updated_features:
            updated_features.append(col)

    if "connected_clients" in out_train.columns:
        train_clients = pd.to_numeric(out_train["connected_clients"], errors="coerce")
        client_med = float(train_clients.median()) if train_clients.notna().any() else 1.0
        client_mean = float(train_clients.mean()) if train_clients.notna().any() else 1.0
        client_std = float(train_clients.std()) if float(train_clients.std()) > 1e-8 else 1.0

        for part in (out_train, out_val, out_test):
            c_vals = pd.to_numeric(part["connected_clients"], errors="coerce").fillna(client_med)
            part["connected_clients_clean"] = c_vals
            part["connected_clients_z"] = (c_vals - client_mean) / client_std
            part["clients_growth_ratio"] = c_vals / max(client_mean, 1e-6)

        for feat in ["connected_clients_clean", "connected_clients_z", "clients_growth_ratio"]:
            if feat not in updated_features:
                updated_features.append(feat)

    # Temperature delta between outdoor and indoor / weather if available
    if "average_outside_temperature" in out_train.columns and "average_inside_temperature" in out_train.columns:
        for part in (out_train, out_val, out_test):
            part["temp_indoor_outdoor_diff"] = part["average_inside_temperature"] - part["average_outside_temperature"]
        if "temp_indoor_outdoor_diff" not in updated_features:
            updated_features.append("temp_indoor_outdoor_diff")

    return out_train, out_val, out_test, updated_features


def _compute_timestamp_lag_and_rolling_for_split(
    split_df: pd.DataFrame,
    history_df: pd.DataFrame,
    target_col: str,
    lags_hours: Tuple[int, ...] = (1, 24, 168),
    rolling_windows_hours: Tuple[int, ...] = (3, 24),
) -> pd.DataFrame:
    """Compute exact timestamp-aligned lag and causal rolling features per substation.

    Leakage note: For any timestamp `t` in `split_df`, lag `k` looks up the exact timestamp
    `t - pd.Timedelta(hours=k)` from `history_df` (which contains only timestamps strictly
    prior to `t` and never uses future rows or validation/test targets to predict earlier rows).
    Rolling window `W` computes the mean over strictly past timestamps `[t - W hours, t - 1 hour]`,
    never including `t` itself or any future timestamp. Missing hours in the series remain NaN
    rather than shifting to an adjacent present row.
    """
    out = split_df.copy()
    out["timestamp_local"] = pd.to_datetime(out["timestamp_local"], errors="coerce")

    # Initialize columns
    lag_cols = [f"{target_col}_lag_{h}h" for h in lags_hours]
    roll_cols = [f"{target_col}_roll_mean_{w}h" for w in rolling_windows_hours]
    for col in lag_cols + roll_cols:
        out[col] = np.nan

    hist = history_df[["substation", "timestamp_local", target_col]].dropna(subset=["timestamp_local"]).copy()
    hist["timestamp_local"] = pd.to_datetime(hist["timestamp_local"], errors="coerce")

    for sub, idx in out.groupby("substation", observed=False).groups.items():
        sub_out = out.loc[idx, ["timestamp_local"]].copy()
        sub_out["_orig_idx"] = idx

        sub_hist = hist[hist["substation"].astype(str) == str(sub)].drop_duplicates(subset=["timestamp_local"])
        if sub_hist.empty:
            continue

        hist_series = sub_hist.set_index("timestamp_local")[target_col].sort_index()

        # Exact timestamp lags: value at t - h hours (NaN if that exact hour is missing)
        for h in lags_hours:
            lag_col = f"{target_col}_lag_{h}h"
            lookup_times = sub_out["timestamp_local"] - pd.Timedelta(hours=h)
            mapped = lookup_times.map(hist_series).to_numpy(dtype=float)
            out.loc[idx, lag_col] = mapped

        # Causal rolling mean over strictly prior hours [t - w hours, t - 1 hour]
        # Reindex onto regular hourly grid covering [min_t - max_w, max_t] so missing hours
        # do not pull in rows from distant timestamps.
        min_t = min(sub_out["timestamp_local"].min(), hist_series.index.min())
        max_t = max(sub_out["timestamp_local"].max(), hist_series.index.max())
        hourly_grid = pd.date_range(start=min_t, end=max_t, freq="h")
        grid_s = hist_series.reindex(hourly_grid)

        for w in rolling_windows_hours:
            roll_col = f"{target_col}_roll_mean_{w}h"
            # Shift by 1 hour so window ends at t - 1h (strictly before t)
            shifted_prior = grid_s.shift(1)
            rolled_prior = shifted_prior.rolling(window=w, min_periods=1).mean()
            out.loc[idx, roll_col] = sub_out["timestamp_local"].map(rolled_prior).to_numpy(dtype=float)

    return out


def transform_lag_and_rolling_target(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = TARGET,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Add timestamp-aligned lag and causal rolling target features without data leakage.

    Leakage note:
    - Training rows only use training history strictly before each timestamp `t`.
    - Validation rows use training + validation history strictly before each timestamp `t`.
    - Test rows use all prior observed history strictly before each timestamp `t` (no future
      leakage; test targets are never used to predict earlier timestamps).
    - Missing hours are preserved as NaN at exact timestamp lookups rather than misaligned by row index.
    """
    train_ordered = _ensure_timestamp_and_sort(train_df)
    val_ordered = _ensure_timestamp_and_sort(val_df)
    test_ordered = _ensure_timestamp_and_sort(test_df)

    out_train = _compute_timestamp_lag_and_rolling_for_split(
        train_ordered, train_ordered, target_col=target_col
    )
    val_history = pd.concat([train_ordered, val_ordered], ignore_index=True)
    out_val = _compute_timestamp_lag_and_rolling_for_split(
        val_ordered, val_history, target_col=target_col
    )
    full_history = pd.concat([train_ordered, val_ordered, test_ordered], ignore_index=True)
    out_test = _compute_timestamp_and_rolling_for_split(
        test_ordered, full_history, target_col=target_col
    )

    added_cols = [
        f"{target_col}_lag_1h",
        f"{target_col}_lag_24h",
        f"{target_col}_lag_168h",
        f"{target_col}_roll_mean_3h",
        f"{target_col}_roll_mean_24h",
    ]
    updated_features = list(dict.fromkeys(feature_cols))
    for col in added_cols:
        if col not in updated_features:
            updated_features.append(col)

    return out_train, out_val, out_test, updated_features


def transform_log_target_and_scaling(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = TARGET,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], str]:
    """Apply `np.log1p` to the non-negative right-skewed target and standardize numeric predictors.

    Leakage note:
    - `np.log1p` is a row-wise monotonic transformation on `target_col` (clamped at >= 0) and
      is inverted via `np.expm1` before computing RMSE on the original energy scale.
    - Standardization mean and standard deviation for numerical features are fitted strictly on
      `train_df` and applied unchanged to `val_df` and `test_df`.
    """
    out_train, out_val, out_test = train_df.copy(), val_df.copy(), test_df.copy()
    work_target = f"{target_col}_log1p"

    for part in (out_train, out_val, out_test):
        raw_y = pd.to_numeric(part[target_col], errors="coerce").clip(lower=0.0)
        part[work_target] = np.log1p(raw_y)

    # Standardize numeric feature columns using train mean/std only
    numeric_cols = [
        c
        for c in feature_cols
        if c in out_train.columns
        and pd.api.types.is_numeric_dtype(out_train[c])
        and not isinstance(out_train[c].dtype, pd.CategoricalDtype)
    ]
    for col in numeric_cols:
        tr_s = pd.to_numeric(out_train[col], errors="coerce")
        mu = float(tr_s.mean()) if tr_s.notna().any() else 0.0
        sd = float(tr_s.std()) if float(tr_s.std()) > 1e-8 else 1.0
        for part in (out_train, out_val, out_test):
            s = pd.to_numeric(part[col], errors="coerce").fillna(mu)
            part[col] = (s - mu) / sd

    return out_train, out_val, out_test, list(dict.fromkeys(feature_cols)), work_target


def _fit_and_eval_split(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: List[str],
    active_target_col: str,
    target_is_log1p: bool,
    original_target_col: str = TARGET,
) -> float:
    """Fit unchanged baseline `HistGradientBoostingRegressor` and return RMSE on original scale."""
    X_train, y_train = prepare_features(train_df, feature_cols, active_target_col)
    X_eval, _ = prepare_features(eval_df, feature_cols, original_target_col)

    model = make_model(random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    preds = model.predict(X_eval)

    if target_is_log1p:
        preds = np.expm1(np.clip(preds, a_min=0.0, a_max=None))

    y_true_orig = pd.to_numeric(eval_df[original_target_col], errors="coerce").to_numpy(dtype=float)
    return float(rmse(y_true_orig, preds))


def run_transformation_experiment() -> pd.DataFrame:
    """Run incremental transformation steps, retain only val-RMSE improvements, and save results."""
    raw_df, _ = load_input_data()
    train_base, val_base, test_base = _get_chronological_splits(raw_df)

    base_features = [c for c in FEATURES if c in train_base.columns]
    val_baseline_rmse = _fit_and_eval_split(
        train_base, val_base, base_features, TARGET, target_is_log1p=False
    )
    test_baseline_rmse = _fit_and_eval_split(
        train_base, test_base, base_features, TARGET, target_is_log1p=False
    )

    records: List[Dict[str, object]] = [
        {
            "step": "0_baseline",
            "retained": True,
            "val_rows": int(len(val_base)),
            "test_rows": int(len(test_base)),
            "val_rmse": round(val_baseline_rmse, 4),
            "test_rmse": round(test_baseline_rmse, 4),
            "val_baseline_rmse": round(val_baseline_rmse, 4),
            "test_baseline_rmse": round(test_baseline_rmse, 4),
            "val_diff_from_baseline": 0.0,
            "test_diff_from_baseline": 0.0,
            "val_diff_from_prev": 0.0,
            "test_diff_from_prev": 0.0,
        }
    ]

    cur_train, cur_val, cur_test = train_base.copy(), val_base.copy(), test_base.copy()
    cur_features = list(base_features)
    cur_target_col = TARGET
    cur_is_log1p = False
    prev_val_rmse = val_baseline_rmse
    prev_test_rmse = test_baseline_rmse

    steps: List[Tuple[str, Callable]] = [
        ("1_substation_and_categoricals", transform_substation_and_categoricals),
        ("2_temporal_features", transform_temporal_features),
        ("3_numerical_and_growth_features", transform_numerical_and_growth_features),
        ("4_lag_and_rolling_target", transform_lag_and_rolling_target),
    ]

    for step_name, step_fn in steps:
        cand_train, cand_val, cand_test, cand_features = step_fn(
            cur_train, cur_val, cur_test, cur_features
        )
        cand_val_rmse = _fit_and_eval_split(
            cand_train, cand_val, cand_features, cur_target_col, target_is_log1p=cur_is_log1p
        )
        cand_test_rmse = _fit_and_eval_split(
            cand_train, cand_test, cand_features, cur_target_col, target_is_log1p=cur_is_log1p
        )

        # Retain strictly based on validation RMSE improvement (never test RMSE)
        retained = cand_val_rmse < prev_val_rmse
        if retained:
            cur_train, cur_val, cur_test, cur_features = (
                cand_train,
                cand_val,
                cand_test,
                cand_features,
            )
            rep_val_rmse = cand_val_rmse
            rep_test_rmse = cand_test_rmse
        else:
            rep_val_rmse = prev_val_rmse
            rep_test_rmse = prev_test_rmse

        val_diff_prev = rep_val_rmse - prev_val_rmse
        test_diff_prev = rep_test_rmse - prev_test_rmse

        records.append(
            {
                "step": step_name,
                "retained": retained,
                "val_rows": int(len(cur_val)),
                "test_rows": int(len(cur_test)),
                "val_rmse": round(rep_val_rmse, 4),
                "test_rmse": round(rep_test_rmse, 4),
                "val_baseline_rmse": round(val_baseline_rmse, 4),
                "test_baseline_rmse": round(test_baseline_rmse, 4),
                "val_diff_from_baseline": round(rep_val_rmse - val_baseline_rmse, 4),
                "test_diff_from_baseline": round(rep_test_rmse - test_baseline_rmse, 4),
                "val_diff_from_prev": round(val_diff_prev, 4),
                "test_diff_from_prev": round(test_diff_prev, 4),
            }
        )

        if retained:
            prev_val_rmse = rep_val_rmse
            prev_test_rmse = rep_test_rmse

    # Step 5: Log1p target + train-fitted numeric scaling
    cand_train, cand_val, cand_test, cand_features, cand_target_col = transform_log_target_and_scaling(
        cur_train, cur_val, cur_test, cur_features, target_col=TARGET
    )
    cand_val_rmse = _fit_and_eval_split(
        cand_train, cand_val, cand_features, cand_target_col, target_is_log1p=True
    )
    cand_test_rmse = _fit_and_eval_split(
        cand_train, cand_test, cand_features, cand_target_col, target_is_log1p=True
    )
    retained_log = cand_val_rmse < prev_val_rmse
    if retained_log:
        cur_train, cur_val, cur_test, cur_features, cur_target_col, cur_is_log1p = (
            cand_train,
            cand_val,
            cand_test,
            cand_features,
            cand_target_col,
            True,
        )
        rep_val_rmse = cand_val_rmse
        rep_test_rmse = cand_test_rmse
    else:
        rep_val_rmse = prev_val_rmse
        rep_test_rmse = prev_test_rmse

    records.append(
        {
            "step": "5_log1p_target_and_scaling",
            "retained": retained_log,
            "val_rows": int(len(cur_val)),
            "test_rows": int(len(cur_test)),
            "val_rmse": round(rep_val_rmse, 4),
            "test_rmse": round(rep_test_rmse, 4),
            "val_baseline_rmse": round(val_baseline_rmse, 4),
            "test_baseline_rmse": round(test_baseline_rmse, 4),
            "val_diff_from_baseline": round(rep_val_rmse - val_baseline_rmse, 4),
            "test_diff_from_baseline": round(rep_test_rmse - test_baseline_rmse, 4),
            "val_diff_from_prev": round(rep_val_rmse - prev_val_rmse, 4),
            "test_diff_from_prev": round(rep_test_rmse - prev_test_rmse, 4),
        }
    )

    summary_df = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(RESULTS_CSV, index=False)
    FINAL_FEATURES_TXT.write_text("\n".join(cur_features) + "\n", encoding="utf-8")

    print("\n=== Transformation Experiment Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved summary table to: {RESULTS_CSV}")
    print(f"Final retained features ({len(cur_features)}): {cur_features}")
    return summary_df


if __name__ == "__main__":
    run_transformation_experiment()
'''

compile(script_code, "src/transformation.py", "exec")
print("Syntax check passed successfully.")


```

```text
Traceback (most recent call last):
  File "<xbox-string>", line 607, in <module>
    compile(script_code, "src/transformation.py", "exec")
  File "src/transformation.py", line 594
    FINAL_FEATURES_TXT.write_text("
                                  ^
SyntaxError: unterminated string literal (detected at line 594)


```

```python
script_code = '''"""Data transformation pipeline for COMP 333 Hydro-Québec hourly energy forecasting.

Run from the repository root:
    python src/transformation.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.integration import integrate_data
from src.baseline import (
    TARGET,
    FEATURES,
    split_data,
    make_model,
    prepare_features,
    rmse,
)

RANDOM_STATE = 42
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_CSV = RESULTS_DIR / "transformation.csv"
FINAL_FEATURES_TXT = RESULTS_DIR / "final_features.txt"

SUBS_CATEGORIES = ["A", "B", "C"]
TRAIN_END = "2024-01-01"
VAL_END = "2024-04-01"


def load_input_data() -> Tuple[pd.DataFrame, str]:
    """Load integrated data and apply `src.cleaning.clean_data` if available."""
    df = integrate_data()
    try:
        from src.cleaning import clean_data  # type: ignore

        df = clean_data(df)
        source_desc = "integrated data cleaned via src.cleaning.clean_data()"
    except (ImportError, AttributeError):
        source_desc = "integrated data from src.integration.integrate_data() (src.cleaning not available)"

    print(f"[Input] Using {source_desc} (shape={df.shape}).")
    return df, source_desc


def _ensure_timestamp_and_sort(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a parsed `timestamp_local` column sorted by substation and time."""
    out = df.copy()
    if "timestamp_local" in out.columns:
        out["timestamp_local"] = pd.to_datetime(out["timestamp_local"], errors="coerce")
    elif {"date", "hour"}.issubset(out.columns):
        out["timestamp_local"] = (
            pd.to_datetime(out["date"], errors="coerce")
            + pd.to_timedelta(out["hour"].astype(int), unit="h")
        )
    else:
        raise ValueError("Dataset must contain `timestamp_local` or (`date`, `hour`) to align timestamps.")

    return out.sort_values(["substation", "timestamp_local"]).reset_index(drop=True)


def _get_chronological_splits(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically: train < 2024-01-01, val 2024-01-01..2024-03-31, test >= 2024-04-01."""
    ordered = _ensure_timestamp_and_sort(df)
    ts = ordered["timestamp_local"]
    train_mask = ts < pd.Timestamp(TRAIN_END)
    val_mask = (ts >= pd.Timestamp(TRAIN_END)) & (ts < pd.Timestamp(VAL_END))
    test_mask = ts >= pd.Timestamp(VAL_END)

    if train_mask.sum() > 0 and val_mask.sum() > 0:
        return (
            ordered.loc[train_mask].copy(),
            ordered.loc[val_mask].copy(),
            ordered.loc[test_mask].copy(),
        )

    splits = split_data(ordered)
    if isinstance(splits, (tuple, list)) and len(splits) == 3:
        return splits[0].copy(), splits[1].copy(), splits[2].copy()
    raise ValueError("Unable to construct train/validation/test chronological splits.")


def transform_substation_and_categoricals(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Cast `substation` to fixed categories and encode demand-response flags/types without leakage.

    Leakage note: `substation` uses fixed domain categories `["A", "B", "C"]`. Frequency encoding
    for `challenge_type` is fitted strictly on `train_df` and applied unchanged to validation/test.
    """
    out_train, out_val, out_test = train_df.copy(), val_df.copy(), test_df.copy()
    updated_features = list(dict.fromkeys(feature_cols))

    for part in (out_train, out_val, out_test):
        if "substation" in part.columns:
            part["substation"] = pd.Categorical(
                part["substation"].astype(str), categories=SUBS_CATEGORIES, ordered=False
            )

    if "substation" not in updated_features and "substation" in out_train.columns:
        updated_features.append("substation")

    for flag_col in ("challenge_flag", "pre_post_challenge_flag"):
        if flag_col in out_train.columns:
            for part in (out_train, out_val, out_test):
                part[flag_col] = pd.to_numeric(part[flag_col], errors="coerce").fillna(0.0)
            if flag_col not in updated_features:
                updated_features.append(flag_col)

    if "challenge_type" in out_train.columns:
        train_types = out_train["challenge_type"].fillna("None").astype(str)
        freq_map = train_types.value_counts(normalize=True).to_dict()
        for part in (out_train, out_val, out_test):
            part["challenge_type_freq"] = (
                part["challenge_type"].fillna("None").astype(str).map(freq_map).fillna(0.0).astype(float)
            )
        if "challenge_type_freq" not in updated_features:
            updated_features.append("challenge_type_freq")

    return out_train, out_val, out_test, updated_features


def transform_temporal_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Extract cyclical calendar encodings and drop redundant columns.

    Leakage note: Cyclical sin/cos encodings and weekend/holiday flags are deterministic functions
    of the known timestamp/calendar attributes at prediction time; no target values are used.
    """
    out_train, out_val, out_test = train_df.copy(), val_df.copy(), test_df.copy()
    updated_features = list(dict.fromkeys(feature_cols))

    for part in (out_train, out_val, out_test):
        ts = pd.to_datetime(part["timestamp_local"], errors="coerce")
        hour = pd.to_numeric(part.get("hour", ts.dt.hour), errors="coerce").fillna(ts.dt.hour)
        dow = pd.to_numeric(part.get("day_of_week", ts.dt.dayofweek), errors="coerce").fillna(ts.dt.dayofweek)
        month = pd.to_numeric(part.get("month", ts.dt.month), errors="coerce").fillna(ts.dt.month)

        part["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        part["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        part["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        part["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        part["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
        part["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

        if "is_weekend" in part.columns and "calendar_is_weekend" in part.columns:
            part["any_weekend"] = (
                (pd.to_numeric(part["is_weekend"], errors="coerce").fillna(0) > 0)
                | (pd.to_numeric(part["calendar_is_weekend"], errors="coerce").fillna(0) > 0)
            ).astype(float)
        elif "is_weekend" in part.columns:
            part["any_weekend"] = (pd.to_numeric(part["is_weekend"], errors="coerce").fillna(0) > 0).astype(float)

        if "is_holiday" in part.columns and "calendar_is_holiday" in part.columns:
            part["any_holiday"] = (
                (pd.to_numeric(part["is_holiday"], errors="coerce").fillna(0) > 0)
                | (pd.to_numeric(part["calendar_is_holiday"], errors="coerce").fillna(0) > 0)
            ).astype(float)

    drop_if_present = {"calendar_is_holiday", "weather_precipitation"}
    updated_features = [c for c in updated_features if c not in drop_if_present]
    for col in [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "any_weekend",
        "any_holiday",
    ]:
        if col in out_train.columns and col not in updated_features:
            updated_features.append(col)

    return out_train, out_val, out_test, updated_features


def transform_numerical_and_growth_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Engineer client-growth ratios and weather/temperature features fitted on train only.

    Leakage note: All imputation medians and client-growth normalization constants are computed
    exclusively on `train_df` and applied unchanged to `val_df` and `test_df`.
    """
    out_train, out_val, out_test = train_df.copy(), val_df.copy(), test_df.copy()
    updated_features = list(dict.fromkeys(feature_cols))

    weather_cols = [
        c
        for c in [
            "weather_temp",
            "weather_humidity",
            "weather_wind_speed",
            "weather_dew_point",
            "average_outside_temperature",
            "average_inside_temperature",
            "average_temperature_setpoint",
            "average_relative_humidity",
            "average_wind_speed",
            "average_solar_radiance",
            "average_snow_precipitation",
        ]
        if c in out_train.columns
    ]

    for col in weather_cols:
        train_vals = pd.to_numeric(out_train[col], errors="coerce")
        med = float(train_vals.median()) if train_vals.notna().any() else 0.0
        for part in (out_train, out_val, out_test):
            part[col] = pd.to_numeric(part[col], errors="coerce").fillna(med)
        if col not in updated_features:
            updated_features.append(col)

    if "connected_clients" in out_train.columns:
        train_clients = pd.to_numeric(out_train["connected_clients"], errors="coerce")
        client_med = float(train_clients.median()) if train_clients.notna().any() else 1.0
        client_mean = float(train_clients.mean()) if train_clients.notna().any() else 1.0
        client_std = float(train_clients.std()) if float(train_clients.std()) > 1e-8 else 1.0

        for part in (out_train, out_val, out_test):
            c_vals = pd.to_numeric(part["connected_clients"], errors="coerce").fillna(client_med)
            part["connected_clients_clean"] = c_vals
            part["connected_clients_z"] = (c_vals - client_mean) / client_std
            part["clients_growth_ratio"] = c_vals / max(client_mean, 1e-6)

        for feat in ["connected_clients_clean", "connected_clients_z", "clients_growth_ratio"]:
            if feat not in updated_features:
                updated_features.append(feat)

    if "average_outside_temperature" in out_train.columns and "average_inside_temperature" in out_train.columns:
        for part in (out_train, out_val, out_test):
            part["temp_indoor_outdoor_diff"] = (
                part["average_inside_temperature"] - part["average_outside_temperature"]
            )
        if "temp_indoor_outdoor_diff" not in updated_features:
            updated_features.append("temp_indoor_outdoor_diff")

    return out_train, out_val, out_test, updated_features


def _compute_timestamp_lag_and_rolling_for_split(
    split_df: pd.DataFrame,
    history_df: pd.DataFrame,
    target_col: str,
    lags_hours: Tuple[int, ...] = (1, 24, 168),
    rolling_windows_hours: Tuple[int, ...] = (3, 24),
) -> pd.DataFrame:
    """Compute exact timestamp-aligned lags and strictly causal rolling means per substation.

    Leakage note: Lag `h` looks up exact timestamp `t - h hours` from `history_df`, and rolling
    window `w` averages strictly prior timestamps `[t - w hours, t - 1 hour]`. Missing hours
    are not bridged across gaps by row index.
    """
    out = split_df.copy()
    out["timestamp_local"] = pd.to_datetime(out["timestamp_local"], errors="coerce")

    for h in lags_hours:
        out[f"{target_col}_lag_{h}h"] = np.nan
    for w in rolling_windows_hours:
        out[f"{target_col}_roll_mean_{w}h"] = np.nan

    hist = history_df[["substation", "timestamp_local", target_col]].dropna(subset=["timestamp_local"]).copy()
    hist["timestamp_local"] = pd.to_datetime(hist["timestamp_local"], errors="coerce")

    for sub, idx in out.groupby("substation", observed=False).groups.items():
        sub_out = out.loc[idx, ["timestamp_local"]].copy()
        sub_hist = hist[hist["substation"].astype(str) == str(sub)].drop_duplicates(subset=["timestamp_local"])
        if sub_hist.empty:
            continue

        hist_series = sub_hist.set_index("timestamp_local")[target_col].sort_index()

        for h in lags_hours:
            lookup_times = sub_out["timestamp_local"] - pd.Timedelta(hours=h)
            out.loc[idx, f"{target_col}_lag_{h}h"] = lookup_times.map(hist_series).to_numpy(dtype=float)

        min_t = min(sub_out["timestamp_local"].min(), hist_series.index.min())
        max_t = max(sub_out["timestamp_local"].max(), hist_series.index.max())
        hourly_grid = pd.date_range(start=min_t, end=max_t, freq="h")
        shifted_prior = hist_series.reindex(hourly_grid).shift(1)

        for w in rolling_windows_hours:
            rolled_prior = shifted_prior.rolling(window=w, min_periods=1).mean()
            out.loc[idx, f"{target_col}_roll_mean_{w}h"] = (
                sub_out["timestamp_local"].map(rolled_prior).to_numpy(dtype=float)
            )

    return out


def transform_lag_and_rolling_target(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = TARGET,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Add leakage-free timestamp-aligned lag (1h, 24h, 168h) and rolling (3h, 24h) features."""
    train_ordered = _ensure_timestamp_and_sort(train_df)
    val_ordered = _ensure_timestamp_and_sort(val_df)
    test_ordered = _ensure_timestamp_and_sort(test_df)

    out_train = _compute_timestamp_lag_and_rolling_for_split(
        train_ordered, train_ordered, target_col=target_col
    )
    val_history = pd.concat([train_ordered, val_ordered], ignore_index=True)
    out_val = _compute_timestamp_lag_and_rolling_for_split(
        val_ordered, val_history, target_col=target_col
    )
    full_history = pd.concat([train_ordered, val_ordered, test_ordered], ignore_index=True)
    out_test = _compute_timestamp_lag_and_rolling_for_split(
        test_ordered, full_history, target_col=target_col
    )

    added_cols = [
        f"{target_col}_lag_1h",
        f"{target_col}_lag_24h",
        f"{target_col}_lag_168h",
        f"{target_col}_roll_mean_3h",
        f"{target_col}_roll_mean_24h",
    ]
    updated_features = list(dict.fromkeys(feature_cols))
    for col in added_cols:
        if col not in updated_features:
            updated_features.append(col)

    return out_train, out_val, out_test, updated_features


def transform_log_target_and_scaling(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = TARGET,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], str]:
    """Apply `np.log1p` to right-skewed target and standardize numeric predictors on train only.

    Leakage note: Scaling parameters (mean and std) are fit strictly on `train_df` and applied
    unchanged to `val_df` and `test_df`. `np.expm1` is applied to predictions prior to RMSE.
    """
    out_train, out_val, out_test = train_df.copy(), val_df.copy(), test_df.copy()
    work_target = f"{target_col}_log1p"

    for part in (out_train, out_val, out_test):
        raw_y = pd.to_numeric(part[target_col], errors="coerce").clip(lower=0.0)
        part[work_target] = np.log1p(raw_y)

    numeric_cols = [
        c
        for c in feature_cols
        if c in out_train.columns
        and pd.api.types.is_numeric_dtype(out_train[c])
        and not isinstance(out_train[c].dtype, pd.CategoricalDtype)
    ]
    for col in numeric_cols:
        tr_s = pd.to_numeric(out_train[col], errors="coerce")
        mu = float(tr_s.mean()) if tr_s.notna().any() else 0.0
        sd = float(tr_s.std()) if float(tr_s.std()) > 1e-8 else 1.0
        for part in (out_train, out_val, out_test):
            s = pd.to_numeric(part[col], errors="coerce").fillna(mu)
            part[col] = (s - mu) / sd

    return out_train, out_val, out_test, list(dict.fromkeys(feature_cols)), work_target


def _fit_and_eval_split(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: List[str],
    active_target_col: str,
    target_is_log1p: bool,
    original_target_col: str = TARGET,
) -> float:
    """Fit unchanged baseline `HistGradientBoostingRegressor` and return RMSE on original scale."""
    X_train, y_train = prepare_features(train_df, feature_cols, active_target_col)
    X_eval, _ = prepare_features(eval_df, feature_cols, original_target_col)

    model = make_model(random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    preds = model.predict(X_eval)

    if target_is_log1p:
        preds = np.expm1(np.clip(preds, a_min=0.0, a_max=None))

    y_true_orig = pd.to_numeric(eval_df[original_target_col], errors="coerce").to_numpy(dtype=float)
    return float(rmse(y_true_orig, preds))


def run_transformation_experiment() -> pd.DataFrame:
    """Run incremental transformations, retain only val-RMSE improvements, and save outputs."""
    raw_df, _ = load_input_data()
    train_base, val_base, test_base = _get_chronological_splits(raw_df)

    base_features = [c for c in FEATURES if c in train_base.columns]
    val_baseline_rmse = _fit_and_eval_split(
        train_base, val_base, base_features, TARGET, target_is_log1p=False
    )
    test_baseline_rmse = _fit_and_eval_split(
        train_base, test_base, base_features, TARGET, target_is_log1p=False
    )

    records: List[Dict[str, object]] = [
        {
            "step": "0_baseline",
            "retained": True,
            "val_rows": int(len(val_base)),
            "test_rows": int(len(test_base)),
            "val_rmse": round(val_baseline_rmse, 4),
            "test_rmse": round(test_baseline_rmse, 4),
            "val_baseline_rmse": round(val_baseline_rmse, 4),
            "test_baseline_rmse": round(test_baseline_rmse, 4),
            "val_diff_from_baseline": 0.0,
            "test_diff_from_baseline": 0.0,
            "val_diff_from_prev": 0.0,
            "test_diff_from_prev": 0.0,
        }
    ]

    cur_train, cur_val, cur_test = train_base.copy(), val_base.copy(), test_base.copy()
    cur_features = list(base_features)
    cur_target_col = TARGET
    cur_is_log1p = False
    prev_val_rmse = val_baseline_rmse
    prev_test_rmse = test_baseline_rmse

    steps: List[Tuple[str, Callable]] = [
        ("1_substation_and_categoricals", transform_substation_and_categoricals),
        ("2_temporal_features", transform_temporal_features),
        ("3_numerical_and_growth_features", transform_numerical_and_growth_features),
        ("4_lag_and_rolling_target", transform_lag_and_rolling_target),
    ]

    for step_name, step_fn in steps:
        cand_train, cand_val, cand_test, cand_features = step_fn(
            cur_train, cur_val, cur_test, cur_features
        )
        cand_val_rmse = _fit_and_eval_split(
            cand_train, cand_val, cand_features, cur_target_col, target_is_log1p=cur_is_log1p
        )
        cand_test_rmse = _fit_and_eval_split(
            cand_train, cand_test, cand_features, cur_target_col, target_is_log1p=cur_is_log1p
        )

        retained = cand_val_rmse < prev_val_rmse
        if retained:
            cur_train, cur_val, cur_test, cur_features = (
                cand_train,
                cand_val,
                cand_test,
                cand_features,
            )
            rep_val_rmse = cand_val_rmse
            rep_test_rmse = cand_test_rmse
        else:
            rep_val_rmse = prev_val_rmse
            rep_test_rmse = prev_test_rmse

        records.append(
            {
                "step": step_name,
                "retained": retained,
                "val_rows": int(len(cur_val)),
                "test_rows": int(len(cur_test)),
                "val_rmse": round(rep_val_rmse, 4),
                "test_rmse": round(rep_test_rmse, 4),
                "val_baseline_rmse": round(val_baseline_rmse, 4),
                "test_baseline_rmse": round(test_baseline_rmse, 4),
                "val_diff_from_baseline": round(rep_val_rmse - val_baseline_rmse, 4),
                "test_diff_from_baseline": round(rep_test_rmse - test_baseline_rmse, 4),
                "val_diff_from_prev": round(rep_val_rmse - prev_val_rmse, 4),
                "test_diff_from_prev": round(rep_test_rmse - prev_test_rmse, 4),
            }
        )

        if retained:
            prev_val_rmse = rep_val_rmse
            prev_test_rmse = rep_test_rmse

    cand_train, cand_val, cand_test, cand_features, cand_target_col = transform_log_target_and_scaling(
        cur_train, cur_val, cur_test, cur_features, target_col=TARGET
    )
    cand_val_rmse = _fit_and_eval_split(
        cand_train, cand_val, cand_features, cand_target_col, target_is_log1p=True
    )
    cand_test_rmse = _fit_and_eval_split(
        cand_train, cand_test, cand_features, cand_target_col, target_is_log1p=True
    )
    retained_log = cand_val_rmse < prev_val_rmse
    if retained_log:
        cur_train, cur_val, cur_test, cur_features, cur_target_col, cur_is_log1p = (
            cand_train,
            cand_val,
            cand_test,
            cand_features,
            cand_target_col,
            True,
        )
        rep_val_rmse = cand_val_rmse
        rep_test_rmse = cand_test_rmse
    else:
        rep_val_rmse = prev_val_rmse
        rep_test_rmse = prev_test_rmse

    records.append(
        {
            "step": "5_log1p_target_and_scaling",
            "retained": retained_log,
            "val_rows": int(len(cur_val)),
            "test_rows": int(len(cur_test)),
            "val_rmse": round(rep_val_rmse, 4),
            "test_rmse": round(rep_test_rmse, 4),
            "val_baseline_rmse": round(val_baseline_rmse, 4),
            "test_baseline_rmse": round(test_baseline_rmse, 4),
            "val_diff_from_baseline": round(rep_val_rmse - val_baseline_rmse, 4),
            "test_diff_from_baseline": round(rep_test_rmse - test_baseline_rmse, 4),
            "val_diff_from_prev": round(rep_val_rmse - prev_val_rmse, 4),
            "test_diff_from_prev": round(rep_test_rmse - prev_test_rmse, 4),
        }
    )

    summary_df = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(RESULTS_CSV, index=False)
    FINAL_FEATURES_TXT.write_text("\\n".join(cur_features) + "\\n", encoding="utf-8")

    print("\\n=== Transformation Experiment Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\\nSaved summary table to: {RESULTS_CSV}")
    print(f"Final retained features ({len(cur_features)}): {cur_features}")
    return summary_df


if __name__ == "__main__":
    run_transformation_experiment()
'''

compile(script_code, "src/transformation.py", "exec")
print("Syntax check passed successfully.")


```

```text
Syntax check passed successfully.


```

Here is the transformation analysis and implementation for the **COMP 333** Hydro-Québec hourly energy forecasting project (`total_energy_consumed`, Jan 2022 – Jun 2024, evaluated via RMSE on the original scale).

---

## 1. Feature Analysis & Expected Impact on RMSE

### Biggest Expected Drivers of RMSE Reduction

1. **Timestamp-aligned lag and rolling target features (`1h`, `24h`, `168h` lags and `3h`, `24h` causal rolling means)**: Hourly electricity consumption has strong autocorrelation, daily load cycles, and weekly schedules. Because validation RMSE (`107.23`) is much higher than test RMSE (`34.87`)—likely due to winter heating peaks and demand-response events (`challenge_flag` rising from ~0.7% in train to ~5.5% in validation)—recent consumption history gives the model immediate context on prevailing load regimes.


2. **Client-growth normalization & demand-response features**: Because `connected_clients` grows over time (e.g., ~40 to ~52 for substation A) and `challenge_flag` marks demand-response events, explicit event flags (`challenge_flag`, `pre_post_challenge_flag`) and client-growth ratios help the model distinguish structural client growth and load curtailment events from baseline demand.


3. **Target transformation (`np.log1p` with `np.expm1` inversion)**: Because `total_energy_consumed` is heavily right-skewed with extreme spikes (max `32,240` vs. median `~96` for substation A), training on `log1p(y)` reduces extreme-spike gradient domination in `HistGradientBoostingRegressor`, though whether it beats raw RMSE on validation must be tested empirically and retained only if validation RMSE improves.



### Feature Group Recommendations

* **Numerical features**:
* **Weather (`weather_temp`, `weather_humidity`, `weather_wind_speed`, `weather_dew_point`, `average_outside_temperature`, `average_inside_temperature`, `average_temperature_setpoint`, `average_relative_humidity`, `average_wind_speed`, `average_solar_radiance`, `average_snow_precipitation`)**: Impute missing values using **training-set medians** (never validation/test). Drop `weather_precipitation` if entirely empty. Add `temp_indoor_outdoor_diff` (`average_inside_temperature - average_outside_temperature`) when available to capture heating/thermal gradient demand.


* **`connected_clients`**: Impute missing values with the training median and add `connected_clients_z` (train mean/std) and `clients_growth_ratio` (`connected_clients / train_mean`) so the model sees relative expansion over time.




* **Categorical features**:
* **`substation`**: Keep as a fixed-category pandas `Categorical` (`["A", "B", "C"]`) so `HistGradientBoostingRegressor` uses native categorical splits (`categorical_features="from_dtype"`) consistently across train, validation, and test.


* **Demand-response columns (`challenge_flag`, `pre_post_challenge_flag`, `challenge_type`)**: Include numeric `challenge_flag` and `pre_post_challenge_flag`, and encode `challenge_type` via **training-set frequency encoding** (`challenge_type_freq`, mapping unseen categories to `0.0`) rather than peeking at validation/test event distributions.




* **Temporal features**:
* Extract cyclical encodings (`hour_sin`/`hour_cos` with period 24, `dow_sin`/`dow_cos` with period 7, `month_sin`/`month_cos` with period 12) from the known timestamp/calendar fields, and consolidate redundant weekend/holiday indicators (`any_weekend`, `any_holiday`) while removing duplicate/empty columns.





---

## 2. Categorical Encoding for `HistGradientBoostingRegressor`

* **`substation`**: Cast explicitly to `pd.Categorical(..., categories=["A", "B", "C"])` across all splits so scikit-learn's `HistGradientBoostingRegressor` (`categorical_features="from_dtype"`) handles it natively as a low-cardinality nominal category without arbitrary ordinal ordering.


* **Demand-response flags & type**: Keep binary/numeric flags (`challenge_flag`, `pre_post_challenge_flag`) as floats (`0.0`/`1.0`), and map `challenge_type` to a training-fitted frequency score (`challenge_type_freq`) so high-level event regimes are represented without fitting on validation/test.



---

## 3. Temporal Features & Sine/Cosine Encodings

* **Extract / keep**: Keep or compute `hour_sin`/`hour_cos` (24h), `dow_sin`/`dow_cos` (7d), and `month_sin`/`month_cos` (12m), plus combined `any_weekend` and `any_holiday` indicators.
* **Why sine/cosine helps**: Cyclical encodings preserve continuity across boundaries (e.g., hour `23` to `0`, day `6` to `0`, month `12` to `1`), while keeping raw `hour`, `month`, and `day` still lets tree splits isolate exact hour-of-day or day-of-month thresholds when helpful.

---

## 4. Lag and Rolling Target Features, Missing Hours, and Leakage Prevention

* **Recommended lags & windows**:
* **Lags**: `1h` (immediate momentum), `24h` (same hour yesterday), and `168h` (same hour last week).
* **Causal rolling means**: `3h` (short-term spike/event context) and `24h` (rolling daily average level).


* **Handling the 353 missing hours per substation**:
* Never compute `.shift(1)` or `.rolling(w)` on raw row order after dropping missing timestamps, because a missing hour would cause row `t - 1` to point to `t - 2h` or earlier.
* Instead, index per substation by `timestamp_local`:
* For lag `h`, look up the exact timestamp `t - pd.Timedelta(hours=h)` (leaving `NaN` if that exact hour is missing; `HistGradientBoostingRegressor` handles `NaN` natively).
* For rolling mean `w`, reindex onto a regular hourly grid (`freq="h"`), shift by `1h` so the window ends at `t - 1h` (strictly before `t`), and compute the rolling mean over `[t - w hours, t - 1 hour]`.




* **Preventing data leakage**:
* **Training split**: Compute lag/rolling values using only training rows strictly prior to `t`.
* **Validation split**: Use combined train + validation history strictly prior to `t` (never future rows).
* **Test split**: Use all prior observed history strictly prior to `t` (never future rows).
* **Tuning rule**: Never use test RMSE to decide whether to keep a feature.



---

## 5. Feature Scaling, Target Log-Transform, and Original-Scale RMSE

* **Feature scaling**: Decision-tree/histogram GBDTs (`HistGradientBoostingRegressor`) are invariant to strictly monotonic feature scaling, so scaling is not strictly required for tree split thresholds; however, standardizing numeric predictors (`(x - mean_train) / std_train`) fitted strictly on the training split is safe and clean when paired with transformation experiments.
* **Target transformation (`np.log1p`)**: Because `total_energy_consumed` is strongly right-skewed with extreme spikes, `np.log1p(np.clip(y, 0, None))` compresses extreme values during training.
* **Reporting RMSE on the original scale**: Always invert predictions back to the original consumption scale via `np.expm1(np.clip(y_pred_log, 0, None))` before calling `rmse(y_true_original, y_pred_original)` so every reported number is directly comparable to the baseline (`107.23` validation, `34.87` test).



---

## 6. Additional Recommended Transformations

* **Indoor–outdoor thermal delta (`temp_indoor_outdoor_diff`)**: Captures heating/cooling drive when both `average_inside_temperature` and `average_outside_temperature` are present.


* **Client-normalized load scale (`clients_growth_ratio`)**: Normalizes `connected_clients` relative to the training mean so multi-year client growth is explicit.



---

## 7. Implementation of `src/transformation.py`

Save this complete script to `src/transformation.py` and run it from the repository root with `python src/transformation.py`:

```python
"""Data transformation pipeline for COMP 333 Hydro-Québec hourly energy forecasting.

Run from the repository root:
    python src/transformation.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.integration import integrate_data
from src.baseline import (
    TARGET,
    FEATURES,
    split_data,
    make_model,
    prepare_features,
    rmse,
)

RANDOM_STATE = 42
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_CSV = RESULTS_DIR / "transformation.csv"
FINAL_FEATURES_TXT = RESULTS_DIR / "final_features.txt"

SUBS_CATEGORIES = ["A", "B", "C"]
TRAIN_END = "2024-01-01"
VAL_END = "2024-04-01"


def load_input_data() -> Tuple[pd.DataFrame, str]:
    """Load integrated data and apply `src.cleaning.clean_data` if available."""
    df = integrate_data()
    try:
        from src.cleaning import clean_data  # type: ignore

        df = clean_data(df)
        source_desc = "integrated data cleaned via src.cleaning.clean_data()"
    except (ImportError, AttributeError):
        source_desc = "integrated data from src.integration.integrate_data() (src.cleaning not available)"

    print(f"[Input] Using {source_desc} (shape={df.shape}).")
    return df, source_desc


def _ensure_timestamp_and_sort(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a parsed `timestamp_local` column sorted by substation and time."""
    out = df.copy()
    if "timestamp_local" in out.columns:
        out["timestamp_local"] = pd.to_datetime(out["timestamp_local"], errors="coerce")
    elif {"date", "hour"}.issubset(out.columns):
        out["timestamp_local"] = (
            pd.to_datetime(out["date"], errors="coerce")
            + pd.to_timedelta(out["hour"].astype(int), unit="h")
        )
    else:
        raise ValueError("Dataset must contain `timestamp_local` or (`date`, `hour`) to align timestamps.")

    return out.sort_values(["substation", "timestamp_local"]).reset_index(drop=True)


def _get_chronological_splits(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically: train < 2024-01-01, val 2024-01-01..2024-03-31, test >= 2024-04-01."""
    ordered = _ensure_timestamp_and_sort(df)
    ts = ordered["timestamp_local"]
    train_mask = ts < pd.Timestamp(TRAIN_END)
    val_mask = (ts >= pd.Timestamp(TRAIN_END)) & (ts < pd.Timestamp(VAL_END))
    test_mask = ts >= pd.Timestamp(VAL_END)

    if train_mask.sum() > 0 and val_mask.sum() > 0:
        return (
            ordered.loc[train_mask].copy(),
            ordered.loc[val_mask].copy(),
            ordered.loc[test_mask].copy(),
        )

    splits = split_data(ordered)
    if isinstance(splits, (tuple, list)) and len(splits) == 3:
        return splits[0].copy(), splits[1].copy(), splits[2].copy()
    raise ValueError("Unable to construct train/validation/test chronological splits.")


def transform_substation_and_categoricals(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Cast `substation` to fixed categories and encode demand-response flags/types without leakage.

    Leakage note: `substation` uses fixed domain categories `["A", "B", "C"]`. Frequency encoding
    for `challenge_type` is fitted strictly on `train_df` and applied unchanged to validation/test.
    """
    out_train, out_val, out_test = train_df.copy(), val_df.copy(), test_df.copy()
    updated_features = list(dict.fromkeys(feature_cols))

    for part in (out_train, out_val, out_test):
        if "substation" in part.columns:
            part["substation"] = pd.Categorical(
                part["substation"].astype(str), categories=SUBS_CATEGORIES, ordered=False
            )

    if "substation" not in updated_features and "substation" in out_train.columns:
        updated_features.append("substation")

    for flag_col in ("challenge_flag", "pre_post_challenge_flag"):
        if flag_col in out_train.columns:
            for part in (out_train, out_val, out_test):
                part[flag_col] = pd.to_numeric(part[flag_col], errors="coerce").fillna(0.0)
            if flag_col not in updated_features:
                updated_features.append(flag_col)

    if "challenge_type" in out_train.columns:
        train_types = out_train["challenge_type"].fillna("None").astype(str)
        freq_map = train_types.value_counts(normalize=True).to_dict()
        for part in (out_train, out_val, out_test):
            part["challenge_type_freq"] = (
                part["challenge_type"].fillna("None").astype(str).map(freq_map).fillna(0.0).astype(float)
            )
        if "challenge_type_freq" not in updated_features:
            updated_features.append("challenge_type_freq")

    return out_train, out_val, out_test, updated_features


def transform_temporal_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Extract cyclical calendar encodings and drop redundant columns.

    Leakage note: Cyclical sin/cos encodings and weekend/holiday flags are deterministic functions
    of the known timestamp/calendar attributes at prediction time; no target values are used.
    """
    out_train, out_val, out_test = train_df.copy(), val_df.copy(), test_df.copy()
    updated_features = list(dict.fromkeys(feature_cols))

    for part in (out_train, out_val, out_test):
        ts = pd.to_datetime(part["timestamp_local"], errors="coerce")
        hour = pd.to_numeric(part.get("hour", ts.dt.hour), errors="coerce").fillna(ts.dt.hour)
        dow = pd.to_numeric(part.get("day_of_week", ts.dt.dayofweek), errors="coerce").fillna(ts.dt.dayofweek)
        month = pd.to_numeric(part.get("month", ts.dt.month), errors="coerce").fillna(ts.dt.month)

        part["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        part["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        part["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        part["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        part["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
        part["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)

        if "is_weekend" in part.columns and "calendar_is_weekend" in part.columns:
            part["any_weekend"] = (
                (pd.to_numeric(part["is_weekend"], errors="coerce").fillna(0) > 0)
                | (pd.to_numeric(part["calendar_is_weekend"], errors="coerce").fillna(0) > 0)
            ).astype(float)
        elif "is_weekend" in part.columns:
            part["any_weekend"] = (pd.to_numeric(part["is_weekend"], errors="coerce").fillna(0) > 0).astype(float)

        if "is_holiday" in part.columns and "calendar_is_holiday" in part.columns:
            part["any_holiday"] = (
                (pd.to_numeric(part["is_holiday"], errors="coerce").fillna(0) > 0)
                | (pd.to_numeric(part["calendar_is_holiday"], errors="coerce").fillna(0) > 0)
            ).astype(float)

    drop_if_present = {"calendar_is_holiday", "weather_precipitation"}
    updated_features = [c for c in updated_features if c not in drop_if_present]
    for col in [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "any_weekend",
        "any_holiday",
    ]:
        if col in out_train.columns and col not in updated_features:
            updated_features.append(col)

    return out_train, out_val, out_test, updated_features


def transform_numerical_and_growth_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Engineer client-growth ratios and weather/temperature features fitted on train only.

    Leakage note: All imputation medians and client-growth normalization constants are computed
    exclusively on `train_df` and applied unchanged to `val_df` and `test_df`.
    """
    out_train, out_val, out_test = train_df.copy(), val_df.copy(), test_df.copy()
    updated_features = list(dict.fromkeys(feature_cols))

    weather_cols = [
        c
        for c in [
            "weather_temp",
            "weather_humidity",
            "weather_wind_speed",
            "weather_dew_point",
            "average_outside_temperature",
            "average_inside_temperature",
            "average_temperature_setpoint",
            "average_relative_humidity",
            "average_wind_speed",
            "average_solar_radiance",
            "average_snow_precipitation",
        ]
        if c in out_train.columns
    ]

    for col in weather_cols:
        train_vals = pd.to_numeric(out_train[col], errors="coerce")
        med = float(train_vals.median()) if train_vals.notna().any() else 0.0
        for part in (out_train, out_val, out_test):
            part[col] = pd.to_numeric(part[col], errors="coerce").fillna(med)
        if col not in updated_features:
            updated_features.append(col)

    if "connected_clients" in out_train.columns:
        train_clients = pd.to_numeric(out_train["connected_clients"], errors="coerce")
        client_med = float(train_clients.median()) if train_clients.notna().any() else 1.0
        client_mean = float(train_clients.mean()) if train_clients.notna().any() else 1.0
        client_std = float(train_clients.std()) if float(train_clients.std()) > 1e-8 else 1.0

        for part in (out_train, out_val, out_test):
            c_vals = pd.to_numeric(part["connected_clients"], errors="coerce").fillna(client_med)
            part["connected_clients_clean"] = c_vals
            part["connected_clients_z"] = (c_vals - client_mean) / client_std
            part["clients_growth_ratio"] = c_vals / max(client_mean, 1e-6)

        for feat in ["connected_clients_clean", "connected_clients_z", "clients_growth_ratio"]:
            if feat not in updated_features:
                updated_features.append(feat)

    if "average_outside_temperature" in out_train.columns and "average_inside_temperature" in out_train.columns:
        for part in (out_train, out_val, out_test):
            part["temp_indoor_outdoor_diff"] = (
                part["average_inside_temperature"] - part["average_outside_temperature"]
            )
        if "temp_indoor_outdoor_diff" not in updated_features:
            updated_features.append("temp_indoor_outdoor_diff")

    return out_train, out_val, out_test, updated_features


def _compute_timestamp_lag_and_rolling_for_split(
    split_df: pd.DataFrame,
    history_df: pd.DataFrame,
    target_col: str,
    lags_hours: Tuple[int, ...] = (1, 24, 168),
    rolling_windows_hours: Tuple[int, ...] = (3, 24),
) -> pd.DataFrame:
    """Compute exact timestamp-aligned lags and strictly causal rolling means per substation.

    Leakage note: Lag `h` looks up exact timestamp `t - h hours` from `history_df`, and rolling
    window `w` averages strictly prior timestamps `[t - w hours, t - 1 hour]`. Missing hours
    are not bridged across gaps by row index.
    """
    out = split_df.copy()
    out["timestamp_local"] = pd.to_datetime(out["timestamp_local"], errors="coerce")

    for h in lags_hours:
        out[f"{target_col}_lag_{h}h"] = np.nan
    for w in rolling_windows_hours:
        out[f"{target_col}_roll_mean_{w}h"] = np.nan

    hist = history_df[["substation", "timestamp_local", target_col]].dropna(subset=["timestamp_local"]).copy()
    hist["timestamp_local"] = pd.to_datetime(hist["timestamp_local"], errors="coerce")

    for sub, idx in out.groupby("substation", observed=False).groups.items():
        sub_out = out.loc[idx, ["timestamp_local"]].copy()
        sub_hist = hist[hist["substation"].astype(str) == str(sub)].drop_duplicates(subset=["timestamp_local"])
        if sub_hist.empty:
            continue

        hist_series = sub_hist.set_index("timestamp_local")[target_col].sort_index()

        for h in lags_hours:
            lookup_times = sub_out["timestamp_local"] - pd.Timedelta(hours=h)
            out.loc[idx, f"{target_col}_lag_{h}h"] = lookup_times.map(hist_series).to_numpy(dtype=float)

        min_t = min(sub_out["timestamp_local"].min(), hist_series.index.min())
        max_t = max(sub_out["timestamp_local"].max(), hist_series.index.max())
        hourly_grid = pd.date_range(start=min_t, end=max_t, freq="h")
        shifted_prior = hist_series.reindex(hourly_grid).shift(1)

        for w in rolling_windows_hours:
            rolled_prior = shifted_prior.rolling(window=w, min_periods=1).mean()
            out.loc[idx, f"{target_col}_roll_mean_{w}h"] = (
                sub_out["timestamp_local"].map(rolled_prior).to_numpy(dtype=float)
            )

    return out


def transform_lag_and_rolling_target(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = TARGET,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Add leakage-free timestamp-aligned lag (1h, 24h, 168h) and rolling (3h, 24h) features."""
    train_ordered = _ensure_timestamp_and_sort(train_df)
    val_ordered = _ensure_timestamp_and_sort(val_df)
    test_ordered = _ensure_timestamp_and_sort(test_df)

    out_train = _compute_timestamp_lag_and_rolling_for_split(
        train_ordered, train_ordered, target_col=target_col
    )
    val_history = pd.concat([train_ordered, val_ordered], ignore_index=True)
    out_val = _compute_timestamp_lag_and_rolling_for_split(
        val_ordered, val_history, target_col=target_col
    )
    full_history = pd.concat([train_ordered, val_ordered, test_ordered], ignore_index=True)
    out_test = _compute_timestamp_lag_and_rolling_for_split(
        test_ordered, full_history, target_col=target_col
    )

    added_cols = [
        f"{target_col}_lag_1h",
        f"{target_col}_lag_24h",
        f"{target_col}_lag_168h",
        f"{target_col}_roll_mean_3h",
        f"{target_col}_roll_mean_24h",
    ]
    updated_features = list(dict.fromkeys(feature_cols))
    for col in added_cols:
        if col not in updated_features:
            updated_features.append(col)

    return out_train, out_val, out_test, updated_features


def transform_log_target_and_scaling(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = TARGET,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], str]:
    """Apply `np.log1p` to right-skewed target and standardize numeric predictors on train only.

    Leakage note: Scaling parameters (mean and std) are fit strictly on `train_df` and applied
    unchanged to `val_df` and `test_df`. `np.expm1` is applied to predictions prior to RMSE.
    """
    out_train, out_val, out_test = train_df.copy(), val_df.copy(), test_df.copy()
    work_target = f"{target_col}_log1p"

    for part in (out_train, out_val, out_test):
        raw_y = pd.to_numeric(part[target_col], errors="coerce").clip(lower=0.0)
        part[work_target] = np.log1p(raw_y)

    numeric_cols = [
        c
        for c in feature_cols
        if c in out_train.columns
        and pd.api.types.is_numeric_dtype(out_train[c])
        and not isinstance(out_train[c].dtype, pd.CategoricalDtype)
    ]
    for col in numeric_cols:
        tr_s = pd.to_numeric(out_train[col], errors="coerce")
        mu = float(tr_s.mean()) if tr_s.notna().any() else 0.0
        sd = float(tr_s.std()) if float(tr_s.std()) > 1e-8 else 1.0
        for part in (out_train, out_val, out_test):
            s = pd.to_numeric(part[col], errors="coerce").fillna(mu)
            part[col] = (s - mu) / sd

    return out_train, out_val, out_test, list(dict.fromkeys(feature_cols)), work_target


def _fit_and_eval_split(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    feature_cols: List[str],
    active_target_col: str,
    target_is_log1p: bool,
    original_target_col: str = TARGET,
) -> float:
    """Fit unchanged baseline `HistGradientBoostingRegressor` and return RMSE on original scale."""
    X_train, y_train = prepare_features(train_df, feature_cols, active_target_col)
    X_eval, _ = prepare_features(eval_df, feature_cols, original_target_col)

    model = make_model(random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    preds = model.predict(X_eval)

    if target_is_log1p:
        preds = np.expm1(np.clip(preds, a_min=0.0, a_max=None))

    y_true_orig = pd.to_numeric(eval_df[original_target_col], errors="coerce").to_numpy(dtype=float)
    return float(rmse(y_true_orig, preds))


def run_transformation_experiment() -> pd.DataFrame:
    """Run incremental transformations, retain only val-RMSE improvements, and save outputs."""
    raw_df, _ = load_input_data()
    train_base, val_base, test_base = _get_chronological_splits(raw_df)

    base_features = [c for c in FEATURES if c in train_base.columns]
    val_baseline_rmse = _fit_and_eval_split(
        train_base, val_base, base_features, TARGET, target_is_log1p=False
    )
    test_baseline_rmse = _fit_and_eval_split(
        train_base, test_base, base_features, TARGET, target_is_log1p=False
    )

    records: List[Dict[str, object]] = [
        {
            "step": "0_baseline",
            "retained": True,
            "val_rows": int(len(val_base)),
            "test_rows": int(len(test_base)),
            "val_rmse": round(val_baseline_rmse, 4),
            "test_rmse": round(test_baseline_rmse, 4),
            "val_baseline_rmse": round(val_baseline_rmse, 4),
            "test_baseline_rmse": round(test_baseline_rmse, 4),
            "val_diff_from_baseline": 0.0,
            "test_diff_from_baseline": 0.0,
            "val_diff_from_prev": 0.0,
            "test_diff_from_prev": 0.0,
        }
    ]

    cur_train, cur_val, cur_test = train_base.copy(), val_base.copy(), test_base.copy()
    cur_features = list(base_features)
    cur_target_col = TARGET
    cur_is_log1p = False
    prev_val_rmse = val_baseline_rmse
    prev_test_rmse = test_baseline_rmse

    steps: List[Tuple[str, Callable]] = [
        ("1_substation_and_categoricals", transform_substation_and_categoricals),
        ("2_temporal_features", transform_temporal_features),
        ("3_numerical_and_growth_features", transform_numerical_and_growth_features),
        ("4_lag_and_rolling_target", transform_lag_and_rolling_target),
    ]

    for step_name, step_fn in steps:
        cand_train, cand_val, cand_test, cand_features = step_fn(
            cur_train, cur_val, cur_test, cur_features
        )
        cand_val_rmse = _fit_and_eval_split(
            cand_train, cand_val, cand_features, cur_target_col, target_is_log1p=cur_is_log1p
        )
        cand_test_rmse = _fit_and_eval_split(
            cand_train, cand_test, cand_features, cur_target_col, target_is_log1p=cur_is_log1p
        )

        retained = cand_val_rmse < prev_val_rmse
        if retained:
            cur_train, cur_val, cur_test, cur_features = (
                cand_train,
                cand_val,
                cand_test,
                cand_features,
            )
            rep_val_rmse = cand_val_rmse
            rep_test_rmse = cand_test_rmse
        else:
            rep_val_rmse = prev_val_rmse
            rep_test_rmse = prev_test_rmse

        records.append(
            {
                "step": step_name,
                "retained": retained,
                "val_rows": int(len(cur_val)),
                "test_rows": int(len(cur_test)),
                "val_rmse": round(rep_val_rmse, 4),
                "test_rmse": round(rep_test_rmse, 4),
                "val_baseline_rmse": round(val_baseline_rmse, 4),
                "test_baseline_rmse": round(test_baseline_rmse, 4),
                "val_diff_from_baseline": round(rep_val_rmse - val_baseline_rmse, 4),
                "test_diff_from_baseline": round(rep_test_rmse - test_baseline_rmse, 4),
                "val_diff_from_prev": round(rep_val_rmse - prev_val_rmse, 4),
                "test_diff_from_prev": round(rep_test_rmse - prev_test_rmse, 4),
            }
        )

        if retained:
            prev_val_rmse = rep_val_rmse
            prev_test_rmse = rep_test_rmse

    cand_train, cand_val, cand_test, cand_features, cand_target_col = transform_log_target_and_scaling(
        cur_train, cur_val, cur_test, cur_features, target_col=TARGET
    )
    cand_val_rmse = _fit_and_eval_split(
        cand_train, cand_val, cand_features, cand_target_col, target_is_log1p=True
    )
    cand_test_rmse = _fit_and_eval_split(
        cand_train, cand_test, cand_features, cand_target_col, target_is_log1p=True
    )
    retained_log = cand_val_rmse < prev_val_rmse
    if retained_log:
        cur_train, cur_val, cur_test, cur_features, cur_target_col, cur_is_log1p = (
            cand_train,
            cand_val,
            cand_test,
            cand_features,
            cand_target_col,
            True,
        )
        rep_val_rmse = cand_val_rmse
        rep_test_rmse = cand_test_rmse
    else:
        rep_val_rmse = prev_val_rmse
        rep_test_rmse = prev_test_rmse

    records.append(
        {
            "step": "5_log1p_target_and_scaling",
            "retained": retained_log,
            "val_rows": int(len(cur_val)),
            "test_rows": int(len(cur_test)),
            "val_rmse": round(rep_val_rmse, 4),
            "test_rmse": round(rep_test_rmse, 4),
            "val_baseline_rmse": round(val_baseline_rmse, 4),
            "test_baseline_rmse": round(test_baseline_rmse, 4),
            "val_diff_from_baseline": round(rep_val_rmse - val_baseline_rmse, 4),
            "test_diff_from_baseline": round(rep_test_rmse - test_baseline_rmse, 4),
            "val_diff_from_prev": round(rep_val_rmse - prev_val_rmse, 4),
            "test_diff_from_prev": round(rep_test_rmse - prev_test_rmse, 4),
        }
    )

    summary_df = pd.DataFrame(records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(RESULTS_CSV, index=False)
    FINAL_FEATURES_TXT.write_text("\n".join(cur_features) + "\n", encoding="utf-8")

    print("\n=== Transformation Experiment Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved summary table to: {RESULTS_CSV}")
    print(f"Final retained features ({len(cur_features)}): {cur_features}")
    return summary_df


if __name__ == "__main__":
    run_transformation_experiment()
```[cite: 1]

```