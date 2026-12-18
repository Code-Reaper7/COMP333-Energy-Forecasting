"""Issue #5: model comparison on the validated Issue #4 feature set.

The original candidate grid is retained and the Issue #4 incumbent is added.
All candidates use log1p targets and are scored in the original units.
Only the chronological training and validation partitions determine the winner.
Run from the repository root: python src/modeling.py
"""

import time
from pathlib import Path
from functools import cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

if __package__:
    from .baseline import TARGET, prepare_features, split_data
    from .feature_selection import load_selected_data
else:
    from baseline import TARGET, prepare_features, split_data
    from feature_selection import load_selected_data

RANDOM_STATE = 4022
RESULTS_DIR = Path("results")
RESULTS_PATH = RESULTS_DIR / "model_comparison.csv"
AUDIT_CSV = RESULTS_DIR / "selected_features.csv"
TIME_COL = "timestamp_local"
SUBSTATION_COL = "substation"
TARGET_TRANSFORM = "log1p"


@cache
def read_selected(audit_path=AUDIT_CSV):
    """Require Issue #4's current output rather than a stale fallback CSV."""
    if not Path(audit_path).exists():
        raise FileNotFoundError("Run src/feature_selection.py first.")
    df, selected_cols = load_selected_data(path=str(audit_path))

    if df.duplicated([TIME_COL, SUBSTATION_COL]).any():
        raise ValueError("Duplicate timestamp/substation keys in selected data.")
    if TARGET in selected_cols or TIME_COL in selected_cols:
        raise ValueError("Target or timestamp included among model predictors.")

    print("Using Issue #4 selected features:", len(selected_cols))
    return df, selected_cols


def read_all(audit_path=AUDIT_CSV):
    return read_selected(audit_path)[0]


@cache
def selected_partitions():
    df, _ = read_selected()
    train, val, test = split_data(df)
    return {"train": train, "val": val, "test": test}


def load_split(split, with_meta=False):
    """Use exactly the Issue #4 predictors, including substation if selected."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split}")

    _, selected_cols = read_selected()
    part = selected_partitions()[split]
    X = prepare_features(part, selected_cols)
    y = part[TARGET]

    if with_meta:
        return X, y, part[[TIME_COL, SUBSTATION_COL]].copy()
    return X, y


def linear(name, cls, **params):
    return {"name": name, "family": "linear", "cls": cls, "params": params}


def forest(name, **params):
    params.update(random_state=RANDOM_STATE, n_jobs=-1)
    return {"name": name, "family": "random_forest", "cls": RandomForestRegressor, "params": params}


def boosting(name, **params):
    params.update(random_state=RANDOM_STATE)
    return {"name": name, "family": "gradient_boosting", "cls": GradientBoostingRegressor, "params": params}

MODELS = [
    {
        "name": "HGB_issue4_incumbent",
        "family": "hist_gradient_boosting",
        "cls": HistGradientBoostingRegressor,
        "params": {
            "categorical_features": "from_dtype",
            "random_state": 42,
            "max_iter": 100,
            "early_stopping": False,
        },
    },
    linear("ols", LinearRegression),
    *[linear(f"ridge_a_{a}", Ridge, alpha=a) for a in (0.1, 1, 10, 100)],
    *[linear(f"lasso_a_{a}", Lasso, alpha=a, max_iter=10000) for a in (0.001, 0.01, 0.1)],
    *[
        linear(f"elasticNet_a_{a}_l1_{r}", ElasticNet, alpha=a, l1_ratio=r, max_iter=10000)
        for a in (0.01, 0.1)
        for r in (0.2, 0.8)
    ],
    forest("RF_light", n_estimators=50, max_depth=5),
    forest("RF_medium", n_estimators=200, max_depth=10),
    forest("RF_mediumdeep", n_estimators=200, max_depth=15),
    forest("RF_large", n_estimators=500, max_depth=None),
    forest("RF_large_regularized", n_estimators=500, max_depth=None, min_samples_leaf=5),
    forest("RF_medium_sqrtFeatures", n_estimators=200, max_depth=10, max_features="sqrt"),
    boosting("GB_conservative", learning_rate=0.05, n_estimators=500, max_depth=3),
    boosting("GB_conservative_subsample", learning_rate=0.05, n_estimators=500, max_depth=3, subsample=0.8),
    boosting("GB_balanced", learning_rate=0.1, n_estimators=200, max_depth=4),
    boosting("GB_aggressive", learning_rate=0.2, n_estimators=100, max_depth=5),
    boosting("GB_aggressive_subsample", learning_rate=0.2, n_estimators=100, max_depth=6, subsample=0.8),
]

def compute_metrics(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        "r2": float(r2_score(y_true, y_pred)),
    }


def build_model(info):
    """Preserve the Issue #4 incumbent's preprocessing; encode other models."""
    model = info["cls"](**info["params"])

    if info["family"] == "hist_gradient_boosting":
        # The Issue #4 estimator accepts categorical data and missing values
        # without external imputation. Keep its configuration unchanged.
        regressor = model
    else:
        numeric = SimpleImputer(strategy="median")
        if info["family"] == "linear":
            numeric = make_pipeline(numeric, StandardScaler())

        preprocessor = ColumnTransformer([
            ("numeric", numeric, make_column_selector(dtype_exclude="category")),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             make_column_selector(dtype_include="category")),
        ], remainder="drop")

        regressor = make_pipeline(preprocessor, model)

    # fit uses log1p(y); predict applies expm1 automatically.
    return TransformedTargetRegressor(
        regressor=regressor,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def evaluate(info, splits):
    model = build_model(info)
    start = time.perf_counter()
    model.fit(*splits["train"])

    columns = list(splits["train"][0].columns)
    row = {
        "name": info["name"],
        "family": info["family"],
        "params": str(info["params"]),
        "target_transform": TARGET_TRANSFORM,
        "n_features": len(columns),
        "features": "|".join(columns),
        "train_rows": len(splits["train"][0]),
        "val_rows": len(splits["val"][0]),
        "duration": round(time.perf_counter() - start, 2),
    }

    for split, (X, y) in splits.items():
        for metric, value in compute_metrics(y, model.predict(X)).items():
            row[f"{split}_{metric}"] = value

    print(f"{row['name']:<25} train_rmse: {row['train_rmse']:.4f} "
          f"val_rmse: {row['val_rmse']:.4f}", flush=True)
    return row


def run_issue_5():
    # Load only training and validation for model comparison.
    splits = {split: load_split(split) for split in ("train", "val")}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    with threadpool_limits(limits=1):
        for info in MODELS:
            try:
                results.append(evaluate(info, splits))
            except Exception as e:
                raise RuntimeError(f"Model {info['name']} failed") from e

            pd.DataFrame(results).to_csv(RESULTS_PATH, index=False)

    results_df = pd.DataFrame(results).sort_values("val_rmse", kind="stable")
    results_df.to_csv(RESULTS_PATH, index=False)
    print("\nBest candidate:", results_df.iloc[0]["name"])
    print("Validation RMSE:", results_df.iloc[0]["val_rmse"])
    return results_df


if __name__ == "__main__":
    start = time.perf_counter()
    run_issue_5()
    print(f"Total duration: {time.perf_counter() - start:.2f}s")
