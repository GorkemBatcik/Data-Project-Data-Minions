"""Train locked Model 1 pipelines, check training-only calibration, and score the holdout."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model1_final_workflow import (
    APPROVED,
    METRICS,
    VIEWS,
    calibrate_on_training,
    refit_locked,
    save_and_verify,
    score_holdout,
    verify_release,
)


def main():
    train, holdout = verify_release(ROOT)
    print(f"Verified {len(train):,} training rows and {len(holdout):,} holdout rows across "
          f"{train.country.nunique()} cuisines.")

    diagnostics = calibrate_on_training(train)
    calibration = pd.DataFrame({
        view: {
            "Original log loss": result["raw_log_loss"],
            "Temperature log loss": result["candidate_log_loss"],
            "Calibration gap before": result["raw_ece"],
            "Calibration gap after": result["candidate_ece"],
            "Selected method": result["method"],
            "Application temperature": result["application_temperature"],
        }
        for view, result in diagnostics.items()
    }).T
    print("\nTraining-only calibration")
    print(calibration.to_string())

    figure_dir = ROOT / "05_results/figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for view, ax in zip(VIEWS, axes):
        ax.plot([0, 1], [0, 1], "--", color="#777777", label="Perfect calibration")
        for key, label, color in (
            ("raw_curve", "Original", "#22577a"),
            ("candidate_curve", "Temperature candidate", "#ba583a"),
        ):
            curve = pd.DataFrame(diagnostics[view][key])
            ax.plot(curve.confidence, curve.observed, "o-", color=color, label=label)
        ax.set(title=f"Model {view}", xlabel="Mean confidence", ylabel="Observed accuracy",
               xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.legend(fontsize=8)
    fig.suptitle("Training-only reliability · Group-aware validation", fontweight="bold")
    fig.savefig(figure_dir / "08_probability_calibration.png", dpi=240)
    plt.close(fig)

    models, fit_seconds = refit_locked(train, diagnostics)
    results = score_holdout(models, fit_seconds, holdout)

    rows = []
    metrics = ("accuracy", "top3_accuracy", "balanced_accuracy")
    for view in VIEWS:
        for index, (key, label) in enumerate(zip(metrics, METRICS)):
            value = results[view][key] * 100
            rows.append({
                "Model": view,
                "Metric": label,
                "Development (%)": APPROVED[view][index],
                "Holdout (%)": value,
                "Difference (pp)": value - APPROVED[view][index],
            })
    print("\nFinal holdout results")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    print("\nPrediction totals and timing")
    print(pd.DataFrame({
        view: {
            "Correct first predictions": result["correct"],
            "Correct top three": result["top3_correct"],
            "Training seconds": result["train_seconds"],
            "Holdout prediction seconds": result["prediction_seconds"],
        }
        for view, result in results.items()
    }).T.round(3).to_string())

    print("\nModel 1B minus Model 1A, percentage points")
    print(pd.Series({
        label: 100 * (results["1B"][key] - results["1A"][key])
        for key, label in zip(metrics, METRICS)
    }).round(5).to_string())

    country_rows = []
    for country in models["1A"].classes_:
        row = {"Cuisine": country}
        for view in VIEWS:
            scores = results[view]["countries"][country]
            row[f"{view} support"] = scores["support"]
            row[f"{view} recall (%)"] = 100 * scores["recall"]
            row[f"{view} Top-3 (%)"] = 100 * scores["top3_accuracy"]
        country_rows.append(row)
    print("\nCountry performance")
    print(pd.DataFrame(country_rows).round(2).to_string(index=False))

    fig = plt.figure(figsize=(14, 11), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[0.6, 1.4])
    for column, view in enumerate(VIEWS):
        ax = fig.add_subplot(grid[0, column])
        comparison = pd.DataFrame([
            {"Metric": label, "Development": APPROVED[view][index],
             "Holdout": results[view][key] * 100}
            for index, (key, label) in enumerate(zip(metrics, METRICS))
        ]).set_index("Metric")
        comparison.plot.barh(ax=ax, color=["#a6b8c2", "#22577a"], width=0.72)
        ax.set(xlim=(0, 100), xlabel="Score (%)", ylabel="", title=f"Model {view}")
        ax.invert_yaxis()
        ax.legend(fontsize=8)
        ax = fig.add_subplot(grid[1, column])
        matrix = np.asarray(results[view]["confusion"])
        labels = list(results[view]["countries"])
        chart = ax.imshow(100 * matrix / matrix.sum(axis=1, keepdims=True),
                          cmap="Blues", vmin=0, vmax=100)
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)),
               xticklabels=labels, yticklabels=labels, title=f"Model {view} · Holdout",
               xlabel="Predicted cuisine", ylabel="Food.com label")
        ax.tick_params(axis="x", labelrotation=90)
        fig.colorbar(chart, ax=ax, shrink=0.68, label="Actual cuisine share (%)")
    fig.suptitle(f"Final Model 1 · Internal holdout ({len(holdout):,} recipes)", fontweight="bold")
    fig.savefig(figure_dir / "09_final_holdout.png", dpi=240)
    plt.close(fig)

    save_and_verify(ROOT, models, diagnostics, results)
    print("\nSaved fitted models and metadata. Reload checks passed.")
    print("Holdout scores are final evaluation results. Do not use them to change model settings.")


if __name__ == "__main__":
    main()
