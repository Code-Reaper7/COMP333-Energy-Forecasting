"""Issue #5: test the validation-selected model on the held-out partition.

Fit on the original training partition only for comparability with Issues #1-4.
Run from the repository root: python src/testing.py
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from threadpoolctl import threadpool_limits

if __package__:
    from .modeling import (
        MODELS, RESULTS_DIR, RESULTS_PATH, SUBSTATION_COL, TIME_COL,
        TARGET_TRANSFORM, build_model, compute_metrics, load_split,
    )
else:
    from modeling import (
        MODELS, RESULTS_DIR, RESULTS_PATH, SUBSTATION_COL, TIME_COL,
        TARGET_TRANSFORM, build_model, compute_metrics, load_split,
    )

FIGURES_DIR = RESULTS_DIR / "figures"


def best_model_row():
    """Reject partial or old comparison files and select only by validation."""
    comparison = pd.read_csv(RESULTS_PATH)
    expected_names = {m["name"] for m in MODELS}
    if (
        len(comparison) != len(MODELS)
        or set(comparison["name"]) != expected_names
        or "target_transform" not in comparison
        or not comparison["target_transform"].eq(TARGET_TRANSFORM).all()
        or not np.isfinite(comparison["val_rmse"]).all()
    ):
        raise ValueError("Run the updated modeling.py to completion first.")

    X_train, _ = load_split("train")
    X_val, _ = load_split("val")
    if (
        not comparison["features"].eq("|".join(X_train.columns)).all()
        or not comparison["train_rows"].eq(len(X_train)).all()
        or not comparison["val_rows"].eq(len(X_val)).all()
    ):
        raise ValueError("The selected features or splits changed. Rerun modeling.py.")

    return comparison.sort_values("val_rmse", kind="stable").iloc[0]


def best_model_name():
    name = best_model_row()["name"]
    print("Best model from validation:", name)
    return name


def train_final_model():
    """Use the same training rows as preceding stages, not train + validation."""
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    winner = best_model_row()
    info = next(m for m in MODELS if m["name"] == winner["name"])
    print("Training model:", info["name"])

    model = build_model(info)
    with threadpool_limits(limits=1):
        model.fit(X_train, y_train)
        val_rmse = compute_metrics(y_val, model.predict(X_val))["rmse"]

    if not np.isclose(val_rmse, winner["val_rmse"], rtol=1e-6, atol=1e-6):
        raise ValueError("Validation RMSE differs from modeling.py. Rerun both in the same environment.")

    return model, info


def reference_scores(test_rows):
    baseline = pd.read_csv(RESULTS_DIR / "baseline.csv")
    base_test = baseline.loc[baseline["split"].eq("test")]
    selection = pd.read_csv(RESULTS_DIR / "feature_selection.csv")
    selected_test = selection.loc[
        selection["split"].eq("test") & selection["selected"].eq(True)
    ]

    if len(base_test) != 1 or len(selected_test) != 1:
        raise ValueError("Missing baseline or selected test results.")
    if int(base_test.iloc[0]["records"]) != test_rows or int(selected_test.iloc[0]["records"]) != test_rows:
        raise ValueError("Test record counts differ across pipeline stages.")

    baseline_rmse = float(base_test.iloc[0]["rmse"])
    if not np.isclose(float(selected_test.iloc[0]["baseline_rmse"]), baseline_rmse,
                      rtol=1e-6, atol=1e-6):
        raise ValueError("Baseline values differ. Rerun baseline and feature selection in one environment.")

    return baseline_rmse, float(selected_test.iloc[0]["rmse"])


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
    X_train, _ = load_split("train")
    X_test, y_test, meta = load_split("test", with_meta=True)

    with threadpool_limits(limits=1):
        predictions = model.predict(X_test)

    preds = meta.assign(actual=y_test, predicted=predictions)
    preds["error"] = preds["predicted"] - preds["actual"]
    preds = preds.sort_values([TIME_COL, SUBSTATION_COL]).reset_index(drop=True)
    metrics = compute_metrics(preds["actual"], preds["predicted"])
    baseline_rmse, selection_rmse = reference_scores(len(preds))

    final = {
        "name": info["name"],
        "family": info["family"],
        "params": str(info["params"]),
        "target_transform": TARGET_TRANSFORM,
        "fit_split": "train_only",
        "train_rows": len(X_train),
        "test_rows": len(preds),
        "n_features": X_test.shape[1],
        "val_rmse": float(best_model_row()["val_rmse"]),
        **{f"test_{k}": v for k, v in metrics.items()},
        "baseline_rmse": baseline_rmse,
        "delta_vs_baseline": metrics["rmse"] - baseline_rmse,
        "improvement_pct": 100 * (baseline_rmse - metrics["rmse"]) / baseline_rmse,
        "feature_selection_rmse": selection_rmse,
        "delta_vs_feature_selection": metrics["rmse"] - selection_rmse,
    }

    preds.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)
    final_df = pd.DataFrame([final])
    final_df.to_csv(RESULTS_DIR / "final_model.csv", index=False)

    by_substation = pd.DataFrame({
        name: compute_metrics(g["actual"], g["predicted"])
        for name, g in preds.groupby(SUBSTATION_COL)
    }).T
    by_substation.to_csv(RESULTS_DIR / "substation_errors.csv", index_label=SUBSTATION_COL)

    plot_per_substation(preds, "actual_vs_predicted.png", (14, 4), draw_time_series)
    plot_per_substation(preds, "scatter.png", (7, 7), draw_scatter)
    plot_error_boxplot(preds)

    print("\nFinal test metrics:")
    print(final_df.drop(columns="params").to_string(index=False))
    print("\nErrors per substation:")
    print(by_substation.to_string())
    return model, final_df, preds


if __name__ == "__main__":
    run_issue_5_testing()
