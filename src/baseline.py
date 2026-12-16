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
    t = pd.to_datetime(df["timestamp_local"])

    train = df[t < "2024-01-01"].copy()

    val = df[
        (t >= "2024-01-01") &
        (t < "2024-04-01")
    ].copy()

    test = df[t >= "2024-04-01"].copy()

    return train, val, test


def make_model():
    return HistGradientBoostingRegressor(
        categorical_features="from_dtype",
        random_state=42,
        max_iter=100,
        early_stopping=False
    )


def prepare_features(df, features=FEATURES):
    X = df[features].copy()

    if "substation" in X:
        X["substation"] = pd.Categorical(
            X["substation"],
            categories=["A", "B", "C"]
        )

    return X


def rmse(y, pred):
    return float(np.sqrt(mean_squared_error(y, pred)))


def run_baseline(df):
    train, val, test = split_data(df)

    model = make_model()

    model.fit(
        prepare_features(train),
        train[TARGET]
    )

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

    Path("results").mkdir(exist_ok=True)

    results.to_csv(
        "results/baseline.csv",
        index=False
    )

    return model, results


if __name__ == "__main__":
    from integration import integrate_data

    run_baseline(integrate_data())