"""Issue #3: Data Transformation.

Applies transformations to the integrated (or cleaned) dataset one step at a
time, retrains the Issue #1 baseline model after each step, and reports
validation/test RMSE on the original consumption scale together with the
difference from the baseline.

Forecast setting: hour-ahead (predict hour t using data observed up to t-1).

Run from the repository root:
    python src/transformation.py
or, e.g. in Colab with the repository root as the working directory:
    from src.transformation import run_transformation, transform
"""

from pathlib import Path
import contextlib
import importlib
import io

import numpy as np
import pandas as pd

# Same import pattern as cleaning.py: works both as a script
# (python src/transformation.py) and as a package (from src.transformation ...).
if __package__:
    from .baseline import (
        TARGET,
        FEATURES as BASELINE_FEATURES,
        split_data,
        make_model,
        prepare_features,
        rmse,
    )
    from .integration import integrate_data
else:
    from baseline import (
        TARGET,
        FEATURES as BASELINE_FEATURES,
        split_data,
        make_model,
        prepare_features,
        rmse,
    )
    from integration import integrate_data

# Forecast setting: HOUR-AHEAD. To predict hour t we may use everything
# observed up to and including hour t-1 (meter readings, sensors), plus the
# same-hour calendar and weather inputs the Issue #1 baseline already uses.
LAGS = [1, 24, 168]            # target value exactly h hours earlier
ROLL_WINDOWS = [24, 168]       # mean target over [t-w, t), excluding hour t

CYCLICAL = [
    "hour_sin", "hour_cos",
    "day_of_week_sin", "day_of_week_cos",
    "month_sin", "month_cos",
]
# Demand-response events are announced to participants in advance, so the
# current hour's event flags are known when the forecast is made.
CHALLENGE = ["challenge_flag", "pre_post_challenge_flag"]
# Building telemetry from the electricity dataset, used from the previous
# hour only (suggested by ChatGPT; the same-hour values are not yet known).
SENSORS = [
    "connected_smart_tstats", "average_temperature_setpoint",
    "average_inside_temperature", "average_outside_temperature",
    "average_relative_humidity", "average_wind_speed",
    "average_solar_radiance", "average_snow_precipitation",
]
LAG_FEATURES = [f"lag_{h}" for h in LAGS]
ROLL_FEATURES = [f"roll_mean_{w}h" for w in ROLL_WINDOWS]
SENSOR_FEATURES = [f"{c}_lag_1" for c in SENSORS]
CAP_QUANTILE = 0.999           # training-target cap per substation


# ---------------------------------------------------------------------------
# Input data
# ---------------------------------------------------------------------------

def load_input():
    """Return (integrated, input_df, source).

    input_df is the Issue #2 cleaned dataset if cleaning.clean_data exists,
    otherwise the integrated dataset. The integrated dataset is also returned
    so the Issue #1 baseline can be reproduced as the reference point.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        integrated = integrate_data()
    name = f"{__package__}.cleaning" if __package__ else "cleaning"
    try:
        clean_data = importlib.import_module(name).clean_data  # Issue #2
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise  # cleaning.py exists but one of its own imports is broken
        print("cleaning.clean_data not found: using the integrated dataset")
        return integrated, integrated, "integrated"
    print("Input: Issue #2 cleaned dataset (cleaning.clean_data)")
    return integrated, clean_data(integrated), "cleaned"


def _lookup(df, column, hours):
    """Value of `column` exactly `hours` earlier at the same substation.

    Looked up by timestamp, not by row position, because each substation has
    353 missing hours; a row shift would silently use the wrong hour.
    A missing earlier hour gives NaN (the model handles NaN natively).
    """
    t = pd.to_datetime(df["timestamp_local"])
    series = pd.Series(
        df[column].values,
        index=pd.MultiIndex.from_arrays([df["substation"], t]),
    )
    keys = pd.MultiIndex.from_arrays(
        [df["substation"], t - pd.Timedelta(hours=hours)]
    )
    return series.reindex(keys).values


def add_lag_features(df):
    """Target lags: 1 h (last reading), 24 h (same hour yesterday),
    168 h (same hour last week). All strictly in the past."""
    df = df.copy()
    for h in LAGS:
        df[f"lag_{h}"] = _lookup(df, TARGET, h)
    return df


def add_rolling_features(df):
    """Mean target over the window [t-w, t).

    closed="left" excludes hour t itself, so the value being predicted never
    enters its own feature. Time-based windows, so missing hours shrink the
    window instead of pulling in older hours.
    """
    df = df.copy()
    t = pd.to_datetime(df["timestamp_local"])
    for w in ROLL_WINDOWS:
        values = pd.Series(np.nan, index=df.index)
        for _, idx in df.groupby("substation").groups.items():
            s = pd.Series(df.loc[idx, TARGET].values, index=t[idx]).sort_index()
            rolled = s.rolling(f"{w}h", closed="left").mean()
            values.loc[idx] = rolled.reindex(t[idx]).values
        df[f"roll_mean_{w}h"] = values
    return df


def add_sensor_features(df):
    """Previous-hour building telemetry (thermostats, inside temperature...)."""
    df = df.copy()
    for c in SENSORS:
        df[f"{c}_lag_1"] = _lookup(df, c, 1)
    return df


def transform(df):
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_sensor_features(df)
    return df


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def training_target(train, log_target, cap):
    """Training labels. Capping uses a per-substation quantile of TRAINING
    labels only; validation/test are always scored on the original values."""
    y = train[TARGET]
    if cap:
        limits = train.groupby("substation")[TARGET].transform(
            "quantile", q=CAP_QUANTILE)
        y = y.clip(upper=limits)
    return np.log1p(y) if log_target else y


def evaluate(df, features, log_target=False, cap=False):
    """Train the baseline model and return RMSE on the original scale."""
    train, val, test = split_data(df)
    model = make_model()
    y = training_target(train, log_target, cap)
    model.fit(prepare_features(train, features), y)

    scores = {}
    for name, part in [("validation", val), ("test", test)]:
        pred = model.predict(prepare_features(part, features))
        if log_target:
            pred = np.expm1(pred)
        scores[name] = (len(part), rmse(part[TARGET], pred))
    return scores


# Candidate steps, tried in this order. Each entry adds features and/or
# changes the training target. A step is kept only if it lowers VALIDATION
# RMSE compared with the last kept step; test RMSE is reported but never used
# for any decision.
STEPS = [
    # (name, extra features, target change)
    ("log1p_target", [], {"log_target": True}),
    ("+lag_1h", ["lag_1"], {}),
    ("+lag_24h", ["lag_24"], {}),
    ("+lag_168h", ["lag_168"], {}),
    ("+rolling_mean_24h", ["roll_mean_24h"], {}),
    ("+rolling_mean_168h", ["roll_mean_168h"], {}),
    ("+challenge_flags", CHALLENGE, {}),
    ("+sensors_previous_hour", SENSOR_FEATURES, {}),
    ("+cyclical_time", CYCLICAL, {}),
    ("cap_training_spikes", [], {"cap": True}),
]


def _fit_predict(df, features, log_target, cap, make_X, model):
    train, val, test = split_data(df)
    model.fit(make_X(train), training_target(train, log_target, cap))
    out = {}
    for name, part in [("validation", val), ("test", test)]:
        pred = model.predict(make_X(part))
        if log_target:
            pred = np.expm1(pred)
        out[name] = (len(part), rmse(part[TARGET], pred))
    return out


def evaluate_scaled(df, features, log_target, cap):
    """Same model with StandardScaler fitted on training rows only."""
    import warnings
    from sklearn.preprocessing import StandardScaler

    train, _, _ = split_data(df)
    num = [c for c in features if c != "substation"]
    with warnings.catch_warnings():
        # weather_precipitation is entirely empty; the scaler warns about it
        warnings.simplefilter("ignore", RuntimeWarning)
        scaler = StandardScaler().fit(train[num].astype(float))

    def make_X(part):
        x = prepare_features(part, features)
        x[num] = scaler.transform(part[num].astype(float))
        return x

    return _fit_predict(df, features, log_target, cap, make_X, make_model())


def evaluate_onehot(df, features, log_target, cap):
    """One-hot substation (categories fixed to A/B/C) instead of native
    categorical support."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    def make_X(part):
        x = prepare_features(part, features).drop(columns="substation")
        for s in ["A", "B", "C"]:
            x[f"substation_{s}"] = (part["substation"] == s).astype(int)
        return x

    model = HistGradientBoostingRegressor(
        random_state=42, max_iter=100, early_stopping=False)
    return _fit_predict(df, features, log_target, cap, make_X, model)


def run_transformation():
    integrated, df, source = load_input()
    df = transform(df)

    rows = []

    def record(step, decision, scores, base, prev):
        """prev=None leaves delta_vs_previous_kept empty (summary row)."""
        for split, (n, score) in scores.items():
            rows.append({
                "stage": "transformation",
                "step": step,
                "decision": decision,
                "input": source,
                "split": split,
                "records": n,
                "rmse": score,
                "baseline_rmse": base[split][1],
                "delta_vs_baseline": score - base[split][1],
                "delta_vs_previous_kept": (
                    np.nan if prev is None else score - prev[split][1]),
            })

    # Reference point: the Issue #1 baseline on the integrated data. All
    # "delta_vs_baseline" values are measured against it.
    base = evaluate(integrated, list(BASELINE_FEATURES))
    record("baseline", "baseline", base, base, base)

    # Starting point: the same model on the input data. Columns removed by
    # cleaning (e.g. the empty weather_precipitation) are skipped.
    start_features = [c for c in BASELINE_FEATURES if c in df.columns]
    state = {"features": start_features, "log_target": False, "cap": False}
    best = evaluate(df, **state)
    if source == "cleaned":
        record("cleaning_issue_2", "input", best, base, base)

    for step, extra, change in STEPS:
        cand = {**state, **change,
                "features": state["features"] + extra}
        scores = evaluate(df, **cand)
        keep = scores["validation"][1] < best["validation"][1]
        record(step, "kept" if keep else "rejected", scores, base, best)
        if keep:
            state, best = cand, scores

    # Diagnostic checks, never applied. Tree splits do not depend on feature
    # scale or on how a 3-level category is encoded, so any difference here
    # comes from histogram binning edges rather than a real effect. They are
    # reported to show the recommendation was tested, not adopted.
    for step, fn in [("check_standard_scaling", evaluate_scaled),
                     ("check_one_hot_substation", evaluate_onehot)]:
        scores = fn(df, **state)
        record(step, "check_not_applied", scores, base, best)

    record("final", "final", best, base, None)

    results = pd.DataFrame(rows)
    print(results[[
        "step", "decision", "split", "rmse",
        "delta_vs_baseline", "delta_vs_previous_kept",
    ]].round(3).to_string(index=False))
    print("\nFinal features:", state["features"])
    print("Log target:", state["log_target"], "| Capped training target:",
          state["cap"])

    Path("results").mkdir(exist_ok=True)
    results.to_csv("results/transformation.csv", index=False)
    return df, results


if __name__ == "__main__":
    run_transformation()
