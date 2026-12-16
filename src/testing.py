# --- NOTES ---


# --- IMPORTS ---
import time
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modeling import SUBSTATION_COL, TIME_COL, compute_metrics, load_split, models_info
# --- CODE ---

FINAL_MODEL_NAME = "GB_conservative_subsample"
# Easily change which model is the best if we change the list of all models we tested

BASELINE_RMSE = None
# get the rmse from the baseline done in #1 when its done

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"
# easily change these if the file / directory structure needs to change 

def train_final_model():
    """
    Retrain the best model to get it
    We have to retrain because the modeling and finding out the best model is in a seperate run
    """
    
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X = pd.concat([X_train, X_val])
    y = pd.concat([y_train, y_val])

    info = next(m for m in models_info if m["name"] == FINAL_MODEL_NAME)
    model = info["cls"](**info["params"])
    if info["scale"]:
        model = make_pipeline(StandardScaler(), model)
    # get the model

    model.fit(X, y)
    # we already know this is the best model done in modeling.py
    
    return model, info


def plot_predictions(preds):
    """
    do i group by substation? because each substation is a subgroup of the dataset so its basically 3 
    """
    
    # --- actual_vs_predicted 3 plots one per substation ---
    groups = preds.groupby(SUBSTATION_COL)
    fig, axes = plt.subplots(groups.ngroups, 1, figsize=(14, 4 * groups.ngroups), squeeze=False)
    for ax, (name, g) in zip(axes[:, 0], groups):
        ax.plot(g[TIME_COL], g["actual"], label="Actual", linewidth=0.8)
        ax.plot(g[TIME_COL], g["predicted"], label="Predicted", linewidth=0.8, alpha=0.8)
        ax.set_title(f"Substation {name}")
        ax.set_ylabel("Energy consumed")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # --- scatter 3 plots for scatter actual vs predicted one for each substation ---
    fig, axes = plt.subplots(groups.ngroups, 1, figsize=(7, 7 * groups.ngroups), squeeze=False)
    for ax, (name, g) in zip(axes[:, 0], groups):
        ax.scatter(g["actual"], g["predicted"], s=5, alpha=0.4)
        limits = [g[["actual", "predicted"]].min().min(), g[["actual", "predicted"]].max().max()]
        ax.plot(limits, limits, "k--", label="Perfect prediction")
        ax.set_title(f"Substation {name}")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "scatter.png", dpi=150)
    plt.close(fig)

    # --- Boxplot of Error in the same plot grouped by substation ---
    fig, ax = plt.subplots(figsize=(8, 5))
    preds.boxplot(column="error", by=SUBSTATION_COL, ax=ax)
    ax.set_title("Prediction Error")
    ax.set_ylabel("Error (pred - actual)")
    fig.suptitle("")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "errors_by_substation.png", dpi=150)
    plt.close(fig)


def run_issue_5_testing():
    
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    model, info = train_final_model()
    X_test, y_test, meta = load_split("test", with_meta=True)

    preds = meta.copy()
    preds["actual"] = y_test
    preds["predicted"] = model.predict(X_test)
    preds["error"] = preds["predicted"] - preds["actual"]
    
    preds.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    metrics = compute_metrics(preds["actual"], preds["predicted"])
    final = {"name": info["name"], "family": info["family"], "params": str(info["params"])}
    final.update({f"test_{k}": v for k, v in metrics.items()})

    if BASELINE_RMSE is not None:
        
        final["baseline_rmse"] = BASELINE_RMSE
        final["improvement_pct"] = (BASELINE_RMSE - metrics["rmse"]) / BASELINE_RMSE * 100

    pd.DataFrame([final]).to_csv(RESULTS_DIR / "final_model.csv", index=False)

    by_substation = pd.DataFrame(
        {name: compute_metrics(g["actual"], g["predicted"]) for name, g in preds.groupby(SUBSTATION_COL)}
    ).T
    
    by_substation.to_csv(RESULTS_DIR / "substation_errors.csv", index_label=SUBSTATION_COL)

    plot_predictions(preds)

    # print(pd.Series(final).to_string())
    print("\nErrors per substation:\n", by_substation)

if __name__ == "__main__":
    run_issue_5_testing()
