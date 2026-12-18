# --- NOTES ---
# --- IMPORTS ---

import time
from pathlib import Path
from functools import cache
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# --- CODE ---

RANDOM_STATE = 4022

RESULTS_DIR = Path("results")
RESULTS_PATH = RESULTS_DIR / "model_comparison.csv"

TARGET = "total_energy_consumed"
TIME_COL = "timestamp_local"
SUBSTATION_COL = "substation"

TRAIN_END = pd.Timestamp("2024-01-01")
VAL_END = pd.Timestamp("2024-04-01")

AUDIT_CSV = Path("results/selected_features.csv")
FALLBACK_CSV = Path("src/issue4_model_input.csv")

try:
    from feature_selection import load_selected_data as _load_selected_data
    
except Exception as e:
    
    print(f"Could not import load_select_data: {e}")
    _load_selected_data = None

def resolve_fallback(data_path_csv):
    
    if data_path_csv.exists():
        return data_path_csv
    else:
        raise FileNotFoundError(f"Backup csv file not found at: {data_path_csv}")

@cache
def read_all(audit_path: Path = AUDIT_CSV, fallback_path: Path = FALLBACK_CSV):
    
    if _load_selected_data is not None and audit_path.exists():
        df, selected_cols = _load_selected_data(path=str(audit_path))
        df = df.copy()
        df[TIME_COL] = pd.to_datetime(df[TIME_COL])
        keep_cols = list(
            dict.fromkeys(
                [TIME_COL, SUBSTATION_COL, TARGET]
                + [c for c in selected_cols if c not in (TIME_COL, SUBSTATION_COL, TARGET)]
            )
        )
        df = df[[c for c in keep_cols if c in df.columns]]
        
        print("Using load_selected_data")
        
    else:
        
        csv_path = resolve_fallback(fallback_path)
        df = pd.read_csv(csv_path, parse_dates=[TIME_COL])
        
        print("Using backup csv file")
    
    df = df.sort_values([TIME_COL, SUBSTATION_COL]).reset_index(drop=True)
    return df

def load_split(split, with_meta=False):

    df = read_all()
    t = df[TIME_COL]

    if split == "train":
        part = df[t < TRAIN_END]
    elif split == "val":
        part = df[(t >= TRAIN_END) & (t < VAL_END)]
    elif split == "test":
        part = df[t >= VAL_END]
    else:
        raise ValueError(f"Unknown split: {split}")

    X = part.drop(columns=[TARGET, TIME_COL, SUBSTATION_COL])
    y = part[TARGET]

    if with_meta:
        return X, y, part[[TIME_COL, SUBSTATION_COL]]
    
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
    
    model = info["cls"](**info["params"])
    imputer = SimpleImputer(strategy="median")
    
    if info["family"] == "linear":
        return make_pipeline(imputer, StandardScaler(), model)
    
    return make_pipeline(imputer, model)

def evaluate(info, splits):
    
    model = build_model(info)

    start = time.time()
    
    model.fit(*splits["train"])
    
    row = {
        "name": info["name"],
        "family": info["family"],
        "params": str(info["params"]),
        "duration": round(time.time() - start, 2),
    }
    
    for split, (X, y) in splits.items():
        
        for metric, value in compute_metrics(y, model.predict(X)).items():
            row[f"{split}_{metric}"] = value

    print(f"{row['name']:<25} train_rmse: {row['train_rmse']:.4f} val_rmse: {row['val_rmse']:.4f}")
    return row

def run_issue_5():
    
    splits = {split: load_split(split) for split in ("train", "val")}
    
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    results = []

    for info in MODELS:
        
        try:
            results.append(evaluate(info, splits))
        
        except Exception as e:
            raise RuntimeError(f"Model {info['name']} failed") from e

        pd.DataFrame(results).to_csv(RESULTS_PATH, index=False)
    
    results_df = pd.DataFrame(results).sort_values("val_rmse", ascending=True)
    results_df.to_csv(RESULTS_PATH, index=False)
    
    print("\nBest candidate:\t", results_df.iloc[0]["name"])

if __name__ == "__main__":

    start = time.time()
    
    run_issue_5()
    
    print(f"Total Duration: {round(time.time() - start, 2)}")