"""Issue #4. Run from the repository root: python src/feature_selection.py

One-hour rolling forecasts: a new reading is available before the next
prediction. Event schedules must be known in advance. See the two CSVs in
results/ for validation trials, final scores and the complete column audit.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

# Support both standalone execution and package imports in Colab.
if __package__:
    from .baseline import FEATURES, TARGET, make_model, prepare_features, rmse, split_data
    from .cleaning import clean_data, fit_cleaner, transform_data
    from .integration import integrate_data
    from .transformation import CHALLENGE, LAG_FEATURES, SENSOR_FEATURES, transform
else:
    from baseline import FEATURES, TARGET, make_model, prepare_features, rmse, split_data
    from cleaning import clean_data, fit_cleaner, transform_data
    from integration import integrate_data
    from transformation import CHALLENGE, LAG_FEATURES, SENSOR_FEATURES, transform

KEYS = ["substation", "timestamp_local"]
# Freeze Issue #3's validation decisions at 48828d6. Its model used log1p(y)
# without capping. Do not rerun its search on the held-out data.
REFERENCE = ([c for c in FEATURES if c != "weather_precipitation"]
             + LAG_FEATURES + ["roll_mean_168h"] + CHALLENGE + SENSOR_FEATURES)
OBSERVED_WEATHER = [c for c in REFERENCE if c.startswith("weather_")]
ELIGIBLE = [c for c in REFERENCE if c not in OBSERVED_WEATHER]
HOLIDAYS = ["is_holiday", "calendar_is_holiday"]


def fit(train, columns, log_target=True):
    y = train[TARGET]
    return make_model().fit(prepare_features(train, columns),
                            np.log1p(y) if log_target else y)


def neg_rmse(model, x, y):
    """Sklearn maximizes the score. A positive importance means RMSE rose."""
    return -rmse(y, np.expm1(model.predict(x)))


def score(model, part, columns, log_target=True):
    x = prepare_features(part, columns)
    if log_target:
        return -neg_rmse(model, x, part[TARGET])
    return rmse(part[TARGET], model.predict(x))


def importance(train, val):
    model = fit(train, ELIGIBLE)
    result = permutation_importance(
        model, prepare_features(val, ELIGIBLE), val[TARGET],
        scoring=neg_rmse, n_repeats=5, random_state=42, n_jobs=1,
    )
    return pd.DataFrame({"permutation_delta_rmse": result.importances_mean,
                         "permutation_sd": result.importances_std}, index=ELIGIBLE)


def candidates(stats, corr):
    """Predefined ablations and rankings. Keep Issue #3's column order."""
    def without(excluded):
        return [c for c in ELIGIBLE if c not in excluded]

    yield "forecast_available", ELIGIBLE
    yield "no_event_schedule", without(CHALLENGE)
    yield "no_sensors", without(SENSOR_FEATURES)
    yield "no_calendar_holiday", without(["calendar_is_holiday"])
    yield "no_meter_holiday", without(["is_holiday"])
    yield "no_holidays", without(HOLIDAYS)
    yield "history_and_station", ["substation"] + LAG_FEATURES + ["roll_mean_168h"]

    ranked = stats.permutation_delta_rmse.sort_values(ascending=False, kind="stable")
    # Only propose dropping highly correlated inputs. Validate the resulting
    # subset as a whole, since substitutes can mask each other's importance.
    keep = []
    for c in ranked.index:
        if c not in corr or not any(abs(corr.at[c, k]) >= .95 for k in keep if k in corr):
            keep.append(c)
    if len(keep) < len(ELIGIBLE):
        yield "prune_correlated", [c for c in ELIGIBLE if c in keep]
    for k in (5, 10, 15, 20):
        yield f"top_{k}", [c for c in ELIGIBLE if c in ranked.index[:k]]
    yield "positive_importance", [c for c in ELIGIBLE if ranked[c] > 0]


def select(train, val):
    """No test partition is accepted by this function."""
    stats = importance(train, val)
    numeric = train.select_dtypes(include=["number", "bool"])
    target_corr = numeric.corrwith(train[TARGET])
    corr = numeric[[c for c in ELIGIBLE if c in numeric]].corr()
    trials = []
    for name, columns in candidates(stats, corr):
        if not columns or any(columns == row["columns"] for row in trials):
            continue
        value = score(fit(train, columns), val, columns)
        trials.append(dict(subset=name, columns=columns, rmse=value))
    winner = min(trials, key=lambda r: (r["rmse"], len(r["columns"])))
    return winner, trials, audit(train, winner, stats, target_corr, corr)


def reason(c, winner):
    if c == TARGET:
        return "Label only"
    if c in OBSERVED_WEATHER:
        return "Observed during the forecast hour, no archived forecast supplied"
    if c in ["connected_clients", *[s.removesuffix("_lag_1") for s in SENSOR_FEATURES]]:
        return "Current-hour measurement unavailable at forecast origin"
    if c in ELIGIBLE:
        if c not in winner["columns"]:
            return "Omitted by lowest validation RMSE subset: " + winner["subset"]
        if c in CHALLENGE:
            return "Pre-announced event schedule assumed available"
        if c in SENSOR_FEATURES:
            return "Prior-hour sensor reading"
        if c in LAG_FEATURES or c.startswith("roll_mean_"):
            return "Past demand at this substation"
        if c == "substation":
            return "Known station identity"
        return "Calendar information available in advance"
    if c in ["date", "timestamp_local", "calendar_year"]:
        return "Time key or trend outside Issue #3 input set"
    if c == "challenge_type":
        return "Event description outside Issue #3 input set"
    if c.startswith("roll_mean_") or c.endswith(("_sin", "_cos")):
        return "Rejected by Issue #3 validation"
    if c.startswith(("calendar_", "official_")) or c == "weekend_holiday":
        return "Alternative calendar encoding outside Issue #3 input set"
    raise ValueError(f"Unreviewed column: {c}")


def audit(train, winner, stats, target_corr, corr):
    rows = []
    for c in train:
        peers = corr[c].drop(c).dropna() if c in corr else pd.Series(dtype=float)
        nearest = peers.abs().idxmax() if len(peers) else None
        rows.append(dict(
            feature=c, eligible=c in ELIGIBLE, selected=c in winner["columns"],
            reason=reason(c, winner), train_unique=train[c].nunique(),
            train_missing=train[c].isna().sum(),
            train_target_r=None if c == TARGET else target_corr.get(c),
            nearest_eligible_numeric=nearest, train_peer_r=peers.get(nearest),
        ))
    return pd.DataFrame(rows).join(stats, on="feature")


def load_selected_data(path="results/selected_features.csv"):
    """Issue #5: return transformed rows and an ordered predictor list.

    Call split_data(df) on the returned frame. Pass only columns to the model.
    The target is in original units and missing history remains NaN.
    """
    table = pd.read_csv(path)
    chosen = set(table.loc[table.selected, "feature"])
    if not chosen or not chosen.issubset(ELIGIBLE):
        raise ValueError("Missing or unsafe feature list")
    columns = [c for c in ELIGIBLE if c in chosen]
    df = transform(clean_data(integrate_data()))
    return df[list(dict.fromkeys(KEYS + [TARGET] + columns))], columns


def check_seasons():
    """Retrospective Gemini sensitivity check. No test scoring or re-selection.

    Compare fixed recipes across expanding 2023 quarters. Fit sensor ranking
    separately inside each fold. Only the pre-2024 history enters transform.
    """
    history = split_data(integrate_data())[0]
    locked = [c for c in ELIGIBLE if c != "is_holiday"]
    core = ["substation", "hour", "day_of_week", "month", *LAG_FEATURES,
            "roll_mean_168h", "calendar_is_holiday", *CHALLENGE]
    t = history["timestamp_local"]
    rows = []
    for q in pd.period_range("2023Q1", "2023Q4", freq="Q"):
        fold_train = history[t < q.start_time]
        fold_history = history[t < (q + 1).start_time]

        # Fit cleaning only on the earlier part of this fold.
        fold_data = transform(transform_data(fold_history, fit_cleaner(fold_train)))
        fold_time = fold_data["timestamp_local"]
        train = fold_data[fold_time < q.start_time]
        val = fold_data[
            (fold_time >= q.start_time) &
            (fold_time < (q + 1).start_time)
        ]
        # Gemini did not specify a count. Use the four largest raw variances
        # as a literal diagnostic only: variance is sensitive to sensor units.
        sensors = train[SENSOR_FEATURES].var().nlargest(4).index.tolist()
        rows.append(dict(quarter=str(q), train=len(train), validation=len(val),
                         selected=score(fit(train, locked), val, locked),
                         gemini=score(fit(train, core+sensors), val, core+sensors),
                         variance_top4="|".join(sensors)))
    results = pd.DataFrame(rows)
    print(results.to_string(index=False))
    print("Mean quarterly RMSE:", results[["selected", "gemini"]].mean())
    return results


def run_feature_selection():
    raw = integrate_data()
    df = transform(clean_data(raw))
    raw_parts, parts = split_data(raw), split_data(df)
    for original, transformed in zip(raw_parts, parts):
        pd.testing.assert_frame_equal(original[KEYS + [TARGET]],
                                      transformed[KEYS + [TARGET]], check_dtype=False)
    train, val, test = parts
    winner, trials, decisions = select(train, val)
    chosen = winner["columns"]
    print("Locked on validation:", winner["subset"], chosen)

    # Only the fixed reference models and the locked winner see the test set.
    original = fit(raw_parts[0], FEATURES, log_target=False)
    previous = fit(train, REFERENCE)
    final = fit(train, chosen)
    rows = []
    for split, part, raw_part in [("validation", val, raw_parts[1]),
                                  ("test", test, raw_parts[2])]:
        base = score(original, raw_part, FEATURES, log_target=False)
        ref = score(previous, part, REFERENCE)
        result = score(final, part, chosen)
        if split == "validation":
            np.testing.assert_allclose(result, winner["rmse"], rtol=1e-10)
        for row in trials if split == "validation" else [winner]:
            value = result if row is winner else row["rmse"]
            rows.append(dict(stage="feature_selection", split=split,
                             subset=row["subset"], selected=row is winner,
                             records=len(part), n_features=len(row["columns"]),
                             baseline_rmse=base, transformation_rmse=ref, rmse=value,
                             delta_vs_baseline=value-base, delta_vs_transformation=value-ref,
                             features="|".join(row["columns"])))
    results = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    results.to_csv("results/feature_selection.csv", index=False)
    decisions.to_csv("results/selected_features.csv", index=False)
    print(results.drop(columns="features").round(4).to_string(index=False))
    return df, chosen, results


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run_feature_selection()
