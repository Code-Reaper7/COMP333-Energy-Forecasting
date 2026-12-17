# --- NOTES ---
# --- IMPORTS ---
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from modeling import (MODELS, RESULTS_DIR, RESULTS_PATH, SUBSTATION_COL, TIME_COL, build_model, compute_metrics, load_split)

# --- CODE ---

BASELINE_RMSE = None

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"

def best_model_name():
    
    comparison = pd.read_csv(RESULTS_PATH)
    
    print(f"Best Model from modeling: {comparison.sort_values('val_rmse').iloc[0]['name']}")
    
    return comparison.sort_values("val_rmse").iloc[0]["name"]

def train_final_model():

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    
    name = best_model_name()
    
    X = pd.concat([X_train, X_val])
    y = pd.concat([y_train, y_val])

    info = next(m for m in MODELS if m["name"] == name)
    print(f"Training model {info['name']}")
    model = build_model(info)
    model.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
    
    return model, info

def save_figure(fig, filename):
    
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close(fig)

def plot_per_substation(preds, filename, figsize, draw):
    
    groups = preds.groupby(SUBSTATION_COL)
    width, height = figsize
    fig, axes = plt.subplots(groups.ngroups, 1, figsize=(width, height * groups.ngroups), squeeze=False)

    for ax, (name, group) in zip(axes[:, 0], groups):
        
        draw(ax, group)
        ax.set_title(f"Substation {name}")
        ax.legend()

    save_figure(fig, filename)
    
def draw_time_series(ax, group):
    
    ax.plot(group[TIME_COL], group["actual"], label="Actual", linewidth=0.8)
    ax.plot(group[TIME_COL], group["predicted"], label="Predicted", linewidth=0.8, alpha=0.8)
    ax.set_ylabel("Energy consumed")
    
def draw_scatter(ax, group):
    
    values = group[["actual", "predicted"]]
    limits = [values.min().min(), values.max().max()]
    
    ax.scatter(group["actual"], group["predicted"], s=5, alpha=0.4)
    ax.plot(limits, limits, "k--", label="Perfect prediction")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    
def plot_error_boxplot(preds):
    
    fig, ax = plt.subplots(figsize=(8, 5))
    preds.boxplot(column="error", by=SUBSTATION_COL, ax=ax)
    
    ax.set_title("Prediction Error")
    ax.set_ylabel("Error (pred - actual)")
    fig.suptitle("")
    save_figure(fig, "errors_by_substation.png")

def run_issue_5_testing():
    
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    model, info = train_final_model()
    X_test, y_test, meta = load_split("test", with_meta=True)

    print(f"Testing the model..")
    preds = meta.assign(actual=y_test, predicted=model.predict(X_test))
    
    preds["error"] = preds["predicted"] - preds["actual"]
    preds.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    metrics = compute_metrics(preds["actual"], preds["predicted"])
    final = {"name": info["name"], "family": info["family"], "params": str(info["params"])}
    final.update({f"test_{k}": v for k, v in metrics.items()})

    if BASELINE_RMSE is not None:
        
        final["baseline_rmse"] = BASELINE_RMSE
        final["improvement_pct"] = (BASELINE_RMSE - metrics["rmse"]) / BASELINE_RMSE * 100

    pd.DataFrame([final]).to_csv(RESULTS_DIR / "final_model.csv", index=False)

    by_substation = pd.DataFrame({name: compute_metrics(g["actual"], g["predicted"]) for name, g in preds.groupby(SUBSTATION_COL)}).T
    
    by_substation.to_csv(RESULTS_DIR / "substation_errors.csv", index_label=SUBSTATION_COL)

    plot_per_substation(preds, "actual_vs_predicted.png", (14, 4), draw_time_series)
    plot_per_substation(preds, "scatter.png", (7, 7), draw_scatter)
    plot_error_boxplot(preds)

    print("\nErrors per substation:\n", by_substation)

if __name__ == "__main__":
    run_issue_5_testing()
