from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error

TARGET = "total_energy_consumed"

FEATURES = [
    "substation",
    "hour",
    "month",
    "day",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "calendar_is_holiday",
    "weather_temp",
    "weather_humidity",
    "weather_wind_speed",
    "weather_dew_point",
    "weather_precipitation"
]


def split_data(df):
    """Create and validate chronological data splits."""

    t = pd.to_datetime(df["timestamp_local"], errors="raise")

    # Validate timestamps and target values
    if t.isna().any():
        raise ValueError("Missing timestamps.")

    if df[TARGET].isna().any():
        raise ValueError("Missing consumption targets.")

    # Training: January 2022 - December 2023
    train = df[t < "2024-01-01"].copy()

    # Validation: January 2024 - March 2024
    val = df[
        (t >= "2024-01-01") &
        (t < "2024-04-01")
    ].copy()

    # Testing: April 2024 - June 2024
    test = df[t >= "2024-04-01"].copy()

    # Verify that no split is empty
    if any(part.empty for part in (train, val, test)):
        raise ValueError("One or more data splits are empty.")

    # Verify that all original records are preserved
    if len(train) + len(val) + len(test) != len(df):
        raise ValueError("Data split did not preserve all records.")

    return train, val, test


def make_model():
    """Create the reproducible baseline regression model."""

    return HistGradientBoostingRegressor(
        categorical_features="from_dtype",
        random_state=42,
        max_iter=100,
        early_stopping=False
    )


def prepare_features(df, features=FEATURES):
    """Prepare the predictor variables for the model."""

    X = df[features].copy()

    if "substation" in X:
        X["substation"] = pd.Categorical(
            X["substation"],
            categories=["A", "B", "C"]
        )

    return X


def rmse(y, pred):
    """Calculate RMSE on the original consumption scale."""

    return float(np.sqrt(mean_squared_error(y, pred)))


def run_baseline(df):
    """Train, evaluate and save the baseline results."""

    train, val, test = split_data(df)

    model = make_model()

    # Train only on the training dataset
    model.fit(
        prepare_features(train),
        train[TARGET]
    )

    # Evaluate validation and test sets
    results = pd.DataFrame([
        {
            "stage": "baseline",
            "split": name,
            "records": len(part),
            "rmse": rmse(
                part[TARGET],
                model.predict(prepare_features(part))
            )
        }
        for name, part in [
            ("validation", val),
            ("test", test)
        ]
    ])

    print("Split sizes:", len(train), len(val), len(test))
    print(results.to_string(index=False))

    # Save baseline evaluation results
    Path("results").mkdir(exist_ok=True)

    results.to_csv(
        "results/baseline.csv",
        index=False
    )

    return model, results


if __name__ == "__main__":
    from integration import integrate_data

    run_baseline(integrate_data())