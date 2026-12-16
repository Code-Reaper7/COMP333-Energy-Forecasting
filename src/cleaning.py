"""Issue #2: reproducible, training-fitted data cleaning.

Run from the repository root: python src/cleaning.py
Import clean_data(df) to obtain a cleaned dataframe for later stages.
"""

from pathlib import Path
import numpy as np
import pandas as pd

if __package__:
    from .baseline import FEATURES, TARGET, make_model, prepare_features, rmse, split_data
else:
    from baseline import FEATURES, TARGET, make_model, prepare_features, rmse, split_data

KEYS = ["substation", "timestamp_local"]
WEATHER = [column for column in FEATURES if column.startswith("weather_")]
FLAGS = ["is_weekend", "is_holiday", "calendar_is_holiday"]


def _check_records(df):
    """Fail explicitly rather than silently dropping evaluation records."""
    if df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate substation/timestamp keys")
    if not df["substation"].isin(["A", "B", "C"]).all():
        raise ValueError("Unexpected substation")
    if not np.isfinite(pd.to_numeric(df[TARGET], errors="coerce")).all():
        raise ValueError("Missing or invalid consumption targets")
    for column, low, high in [("hour", 0, 23), ("month", 1, 12)]:
        if not df[column].between(low, high).all():
            raise ValueError(f"Invalid values in {column}")


def _normalize(df):
    """Apply fixed type and physical validity rules; no fitted statistics."""
    result = df.copy()
    result["timestamp_local"] = pd.to_datetime(result["timestamp_local"], errors="raise")
    result["date"] = pd.to_datetime(result["date"], errors="raise")
    _check_records(result)

    for column in FLAGS:
        values = pd.to_numeric(result[column], errors="raise")
        if not values.isin([0, 1]).all():
            raise ValueError(f"Invalid binary flag in {column}")
        result[column] = values.astype("int8")

    for column in WEATHER:
        values = pd.to_numeric(result[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        if column == "weather_humidity":
            values = values.mask(~values.between(0, 100))
        elif column in ("weather_wind_speed", "weather_precipitation"):
            values = values.mask(values < 0)
        elif column in ("weather_temp", "weather_dew_point"):
            values = values.mask(values < -273.15)
        result[column] = values

    return result


def fit_cleaner(train_df):
    """Learn imputation statistics and outlier thresholds from training only."""
    train = _normalize(train_df)

    # A completely missing training feature cannot teach the model anything.
    # Unnamed: 0 is the exported row index, not a prediction feature.
    drop_columns = [c for c in WEATHER if train[c].isna().all()]
    if "Unnamed: 0" in train:
        drop_columns.append("Unnamed: 0")

    weather_columns = [c for c in WEATHER if c not in drop_columns]
    months = train["timestamp_local"].dt.month
    monthly_medians = train.groupby(months)[weather_columns].median()
    global_medians = train[weather_columns].median()

    # Retain targets. IQR bounds are for investigation, not automatic deletion.
    bounds = {}
    for substation, group in train.groupby("substation"):
        q1, q3 = group[TARGET].quantile([0.25, 0.75])
        iqr = q3 - q1
        bounds[substation] = (float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr))

    return {
        "drop_columns": drop_columns,
        "weather_columns": weather_columns,
        "monthly_medians": monthly_medians,
        "global_medians": global_medians,
        "outlier_bounds": bounds,
    }


def transform_data(df, state):
    """Apply frozen training statistics without dropping rows or changing targets."""
    result = _normalize(df)
    months = result["timestamp_local"].dt.month

    for column in state["weather_columns"]:
        by_month = months.map(state["monthly_medians"][column])
        result[column] = (
            result[column].fillna(by_month).fillna(state["global_medians"][column])
        )

    result = result.drop(columns=state["drop_columns"])
    if result[state["weather_columns"]].isna().any().any():
        raise ValueError("Weather imputation did not resolve missing values")

    pd.testing.assert_frame_equal(
        result[KEYS].reset_index(drop=True),
        df[KEYS].assign(timestamp_local=pd.to_datetime(df["timestamp_local"]))
        .reset_index(drop=True),
    )
    pd.testing.assert_series_equal(result[TARGET], df[TARGET])
    return result


def clean_data(df):
    """Fit on the Issue #1 training partition and return the cleaned full dataset."""
    train, _, _ = split_data(df)
    return transform_data(df, fit_cleaner(train))


def _audit(raw, clean, state):
    print("\n=== CLEANING AUDIT ===")
    print("Records before/after:", len(raw), len(clean))
    print("Exact duplicates:", raw.duplicated().sum())
    print("Duplicate keys:", raw.duplicated(KEYS).sum())
    print("Dropped columns:", state["drop_columns"])
    print("\nWeather missing before:")
    print(raw[WEATHER].isna().sum().to_string())
    print("\nWeather missing after (retained columns):")
    print(clean[state["weather_columns"]].isna().sum().to_string())
    normalized = _normalize(raw)
    print("\nNonmissing weather values invalidated by physical/type rules:")
    print((raw[WEATHER].notna() & normalized[WEATHER].isna()).sum().to_string())

    # Holiday sources appear to use different definitions of observed holidays.
    # Their true meaning cannot be established by guessing, so preserve both.
    conflicts = raw["is_holiday"].astype(int) != raw["calendar_is_holiday"]
    print("\nHoliday disagreements retained:", int(conflicts.sum()))
    print(raw.loc[conflicts, [
        "date", "is_holiday", "calendar_is_holiday", "official_holiday_name"
    ]].drop_duplicates().to_string(index=False))

    train, val, test = split_data(raw)
    print("\nTraining zero consumption:", int(train[TARGET].eq(0).sum()))
    print("Training negative consumption:", int(train[TARGET].lt(0).sum()))
    print("Training outlier bounds and counts:")
    for name, group in train.groupby("substation"):
        lower, upper = state["outlier_bounds"][name]
        flagged = group[TARGET].lt(lower) | group[TARGET].gt(upper)
        print(f"{name}: [{lower:.3f}, {upper:.3f}], flagged={flagged.sum()}")

        # Inspect extreme records with adjacent readings and weather,
        # using training records only. These values never become model features.
        context = group.sort_values("timestamp_local").copy()
        t = context["timestamp_local"]
        context["previous_hour_energy"] = context[TARGET].shift(1).where(
            t.diff().eq(pd.Timedelta(hours=1))
        )
        context["next_hour_energy"] = context[TARGET].shift(-1).where(
            (t.shift(-1) - t).eq(pd.Timedelta(hours=1))
        )
        columns = ["timestamp_local", TARGET, "weather_temp",
                   "previous_hour_energy", "next_hour_energy"]
        print(context.nlargest(3, TARGET)[columns].to_string(index=False))

    # Report counts under the preselected training thresholds for comparison
    # with the original issue count. Evaluation targets are never changed.
    for split_name, part in [("training", train), ("validation", val), ("test", test)]:
        count = 0
        for name, group in part.groupby("substation"):
            lower, upper = state["outlier_bounds"][name]
            count += int((group[TARGET].lt(lower) | group[TARGET].gt(upper)).sum())
        print(f"Flagged {split_name} consumption records: {count}")
    print("Decision: all consumption values retained; flags are not model inputs.")
    print("Sparse challenge and holiday text fields retained for later stages.")


def run_cleaning(df):
    """Reproduce baseline and evaluate cleaning under the same model and splits."""
    train, val, test = split_data(df)
    state = fit_cleaner(train)
    cleaned = transform_data(df, state)
    cleaned_train, cleaned_val, cleaned_test = split_data(cleaned)

    for original, processed in [(train, cleaned_train), (val, cleaned_val),
                                (test, cleaned_test)]:
        pd.testing.assert_frame_equal(original[KEYS], processed[KEYS])
        pd.testing.assert_series_equal(original[TARGET], processed[TARGET])

    _audit(df, cleaned, state)

    # Do not write results/baseline.csv; that file belongs to Issue #1.
    baseline_model = make_model()
    baseline_model.fit(prepare_features(train), train[TARGET])

    clean_features = [c for c in FEATURES if c in cleaned.columns]
    model = make_model()
    model.fit(prepare_features(cleaned_train, features=clean_features),
              cleaned_train[TARGET])

    rows = []
    for name, original, processed in [
        ("validation", val, cleaned_val), ("test", test, cleaned_test)
    ]:
        baseline_score = rmse(
            original[TARGET], baseline_model.predict(prepare_features(original))
        )
        clean_score = rmse(
            processed[TARGET], model.predict(
                prepare_features(processed, features=clean_features)
            )
        )
        rows.append({
            "stage": "cleaning",
            "split": name,
            "records": len(processed),
            "baseline_rmse": baseline_score,
            "rmse": clean_score,
            "delta_rmse": clean_score - baseline_score,
        })

    results = pd.DataFrame(rows)
    print("\n=== BASELINE VS CLEANING ===")
    print(results.to_string(index=False))
    print("Negative delta = improvement.")
    Path("results").mkdir(exist_ok=True)
    results.to_csv("results/cleaning.csv", index=False)
    return cleaned, model, results


if __name__ == "__main__":
    if __package__:
        from .integration import integrate_data
    else:
        from integration import integrate_data

    run_cleaning(integrate_data())
