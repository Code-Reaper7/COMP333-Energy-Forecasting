# --- NOTES ---
"""
List of different models to construct + train:
    Linear family
        - Linear Reg: standard one, Ordinary Least Squares (OLS)
        - Linear Reg: Ridge: alpha = 0.1
        - Linear Reg: Ridge: alpha = 1
        - Linear Reg: Ridge: alpha = 10
        - Linear Reg: Ridge: alpha = 100
        - Linear Reg: Lasso: alpha = 0.001
        - Linear Reg: Lasso: alpha = 0.01
        - Linear Reg: Lasso: alpha = 0.1
        - Linear Reg: ElasticNet: alpha = 0.01, l1_ratio = 0.2
        - Linear Reg: ElasticNet: alpha = 0.01, l1_ratio = 0.8
        - Linear Reg: ElasticNet: alpha = 0.1, l1_ratio = 0.2
        - Linear Reg: ElasticNet: alpha = 0.1, l1_ratio = 0.8
    Random Forest
        - Random Forest: light: n_estimators = 50, max_depth = 5
        - Random Forest: medium: n_estimators = 200, max_depth = 10
        - Random Forest: medium-deep: n_estimators = 200, max_depth = 15
        - Random Forest: large: n_estimators = 500, max_depth = None
        - Random Forest: large + regularized: n_estimators = 500, max_depth = None, min_samples_leaf = 5
        - Random Forest: medium + feature subsampling: n_estimators = 200, max_depth = 10, max_features = "sqrt"
    Gradient Boosting
        - Gradient Boosting: conservative: learning_rate = 0.05, n_estimators = 500, max_depth = 3
        - Gradient Boosting: conservative + subsample: learning_rate = 0.05, n_estimators = 500, max_depth = 3, subsample = 0.8
        - Gradient Boosting: balanced: learning_rate = 0.1, n_estimators = 200, max_depth = 4
        - Gradient Boosting: aggressive: learning_rate = 0.2, n_estimators = 100, max_depth = 5
        - Gradient Boosting: aggressive + subsample: learning_rate = 0.2, n_estimators = 100, max_depth = 6, subsample = 0.8

Data Dependencies from Issue #5: 
    - Data => (raw data? I could split them myself here into train test val, reminder to check the issue #5 to see if it talks about that)

"""

# --- IMPORTS ---
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# --- CODE ---


# constants to change easily --
"""
the values will change depending on how issue #4 and #6 works
For now, it's all assume with the best guess, but will probably change
"""

RANDOM_STATE = 88
RESULTS_PATH = Path("results/model_comparison.csv")
DATA_PATH = Path("src/mock_data.csv")
# debug => obviously this would change, but for now, a mock csv is used
# debug => jsut one csv file that i split into train test and validation

TARGET = "total_energy_consumed"
TIME_COL = "timestamp_local"
SUBSTATION_COL = "substation"
# PLACEHOLDER boundaries: replace with the exact chronological split from Issue #1

TRAIN_END = pd.Timestamp("2023-07-01")
# train: before this date
VAL_END = pd.Timestamp("2024-01-01")
# val: TRAIN_END up to VAL_END; test: VAL_END onwards

def read_all():
    # sorting the incoming data chronologically
    # incase the real data does encode the substations

    df = pd.read_csv(DATA_PATH, parse_dates=[TIME_COL])
    df = df.sort_values([TIME_COL, SUBSTATION_COL]).reset_index(drop=True)
    d = pd.get_dummies(df[SUBSTATION_COL], prefix="substation", drop_first=True, dtype=int)
    return pd.concat([df, d], axis=1)

def load_split(split, with_meta=False):
    """
    Return X, y for one split: "train", "val" or "test".
    With with_meta=True, also return the timestamp and raw substation columns
    needed for visual plots
    
    ** this function should also be used in the testing.py and i just take the test split part instead of the train + val like im doing here
    
    ** if the issue #4 already splits the dataset, then this is not worth it, and the code should just load the data directly
    
    ** split based on timestamp because the github issue mentionned based on chronological split done in issue #1
        when #1 is done and i get more information ill change this part
    """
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
    # assumed these are not needed, but if it should be considered, remove the .drop() and keep the entire dataset
    
    y = part[TARGET]

    if with_meta:
        return X, y, part[[TIME_COL, SUBSTATION_COL]]
    return X, y


def load_data():
    """
    train and validation only, the test set is never loaded here, its used in testing.py to test the models
    Returns X_train, y_train, X_val, y_val.
    """
    print("Start load_data()")

    X_train, y_train = load_split("train")
    print("Done split train")
    X_val, y_val = load_split("val")
    print("done split val")
    return X_train, y_train, X_val, y_val

def cfg(name, family, cls, scale, **params):
    """
    Just a general recipe to give the info to create the model
    returns the instructions to make the model
    this is because i want one model to exist at any point in time during the execution
    """
    
    return {"name": name, "family": family, "cls": cls, "scale": scale, "params": params}

models_info = [
    
    cfg("ols", "linear", LinearRegression, True),
    cfg("ridge_a_0.1", "linear", Ridge, True, alpha=0.1),
    cfg("ridge_a_1", "linear", Ridge, True, alpha=1),
    cfg("ridge_a_10", "linear", Ridge, True, alpha=10),
    cfg("ridge_a_100", "linear", Ridge, True, alpha=100),
    cfg("lasso_a_0.001", "linear", Lasso, True, alpha=0.001, max_iter=10000),
    cfg("lasso_a_0.01", "linear", Lasso, True, alpha=0.01, max_iter=10000),
    cfg("lasso_a_0.1", "linear", Lasso, True, alpha=0.1, max_iter=10000),
    cfg("elasticNet_a_0.01_l1_0.2", "linear", ElasticNet, True, alpha=0.01, l1_ratio=0.2, max_iter=10000),
    cfg("elasticNet_a_0.01_l1_0.8", "linear", ElasticNet, True, alpha=0.01, l1_ratio=0.8, max_iter=10000),
    cfg("elasticNet_a_0.1_l1_0.2", "linear", ElasticNet, True, alpha=0.1, l1_ratio=0.2, max_iter=10000),
    cfg("elasticNet_a_0.1_l1_0.8", "linear", ElasticNet, True, alpha=0.1, l1_ratio=0.8, max_iter=10000),
    
    cfg("RF_light", "random_forest", RandomForestRegressor, False, n_estimators=50, max_depth=5, random_state=RANDOM_STATE, n_jobs=-1),
    cfg("RF_medium", "random_forest", RandomForestRegressor, False, n_estimators=200, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1),
    cfg("RF_mediumdeep", "random_forest", RandomForestRegressor, False, n_estimators=200, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1),
    cfg("RF_large", "random_forest", RandomForestRegressor, False, n_estimators=500, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1),
    cfg("RF_large_regularized", "random_forest", RandomForestRegressor, False, n_estimators=500, max_depth=None, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1),
    cfg("RF_medium_sqrtFeatures", "random_forest", RandomForestRegressor, False, n_estimators=200, max_depth=10, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=-1),

    cfg("GB_conservative", "gradient_boosting", GradientBoostingRegressor, False, learning_rate=0.05, n_estimators=500, max_depth=3, random_state=RANDOM_STATE),
    cfg("GB_conservative_subsample", "gradient_boosting", GradientBoostingRegressor, False, learning_rate=0.05, n_estimators=500, max_depth=3, subsample=0.8, random_state=RANDOM_STATE),
    cfg("GB_balanced", "gradient_boosting", GradientBoostingRegressor, False, learning_rate=0.1, n_estimators=200, max_depth=4, random_state=RANDOM_STATE),
    cfg("GB_aggressive", "gradient_boosting", GradientBoostingRegressor, False, learning_rate=0.2, n_estimators=100, max_depth=5, random_state=RANDOM_STATE),
    cfg("GB_aggressive_subsample", "gradient_boosting", GradientBoostingRegressor, False, learning_rate=0.2, n_estimators=100, max_depth=6, subsample=0.8, random_state=RANDOM_STATE),
]

def compute_metrics(y_true, y_pred):
    """
    The different metrics
    4 are computed, the rmse is ultimately the important one that we will base the choice on
    """
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        "r2": float(r2_score(y_true, y_pred)),
    }


def run_issue_5():

    print("start run_issue_5()")

    X_train, y_train, X_val, y_val = load_data()

    print("Done load_data()")

    results = []

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    # print(f"{'MODEL NAME':<30} {'TRAIN RMSE':>12} {'VAL RMSE':>12} {'VAL MAE':>12} {'VAL MAPE %':>12} {'VAL R2':>8}")
    # print("-" * 91)
    # debug => remove line when done
    
    for m_info in models_info:
        row = {
            "name": m_info["name"],
            "family": m_info["family"],
            "params": str(m_info["params"]),
        }

        try:
            m = m_info["cls"](**m_info["params"])
            if m_info["scale"]:
                m = make_pipeline(StandardScaler(), m)

            start = time.time()
            m.fit(X_train, y_train)
            row["duration"] = round(time.time() - start, 2)
            
            for split, X, y in [("train", X_train, y_train), ("val", X_val, y_val)]:
                for metric, value in compute_metrics(y, m.predict(X)).items():
                    row[f"{split}_{metric}"] = value

        except Exception as e:

            print(f"Something went wrong with model: {m_info['name']}.\nError => {e}")
            exit()

        results.append(row)

        pd.DataFrame(results).to_csv(RESULTS_PATH, index=False)
        # save the current run so that if a crash happens, we wont loose all the previous training performances

        # the model is created in each for loop, so we dont have to worry about memory
        # once the loop is done, the model (under the for loop scope) is free-ed from memory and handled by the gc
        
        # print(f"{row['name']:<30} {row['train_rmse']:>12.4f} {row['val_rmse']:>12.4f} {row['val_mae']:>12.4f} {row['val_mape_pct']:>12.2f} {row['val_r2']:>8.4f}")
        # debug, remove this line before release, during cleanup

    results = pd.DataFrame(results).sort_values("val_rmse")
    results.to_csv(RESULTS_PATH, index=False)
    # last save with the entire performance data

    # print("\nBest candidate:\n", results.iloc[0])
    # debug line, to be removed
    
    """
    whats left => data visualization
    
    what to consider changing => add more model versions to compare?
    """
    
    return

if __name__ == "__main__":

    print(f"start main")

    run_issue_5()