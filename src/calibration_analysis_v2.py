import numpy as np
import pandas as pd
from pathlib import Path

import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import brier_score_loss

from data_split import (
    load_data,
    create_train_test_split,
    RANDOM_STATE
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

REPORTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

CV_FOLDS = 5


def build_tuned_model():

    return RandomForestClassifier(
        n_estimators=500,
        min_samples_split=10,
        min_samples_leaf=1,
        max_features=0.5,
        max_depth=8,
        class_weight=None,
        random_state=RANDOM_STATE,
        n_jobs=1
    )


def create_calibration_table(y_true, probabilities):
    """
    Divide predictions into probability deciles and compare
    predicted risk with the observed default rate.
    """

    calibration_df = pd.DataFrame({
        "actual": np.asarray(y_true),
        "predicted_probability": probabilities
    })

    calibration_df["probability_bin"] = pd.qcut(
        calibration_df["predicted_probability"],
        q=10,
        duplicates="drop"
    )

    summary = (
        calibration_df
        .groupby(
            "probability_bin",
            observed=False
        )
        .agg(
            observations=("actual", "size"),
            mean_predicted_probability=(
                "predicted_probability",
                "mean"
            ),
            observed_default_rate=(
                "actual",
                "mean"
            )
        )
        .reset_index()
    )

    return summary


def main():

    print("Loading processed dataset...")
    df = load_data()

    print("Creating permanent train/test split...")
    X_train, X_test, y_train, y_test = create_train_test_split(df)

    print(f"\nTraining rows: {len(X_train):,}")
    print(f"Final test rows held out: {len(X_test):,}")

    model = build_tuned_model()

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    print(
        "\nGenerating out-of-fold probabilities "
        "for calibration analysis..."
    )

    probabilities = cross_val_predict(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    # -----------------------------
    # Brier score
    # -----------------------------

    model_brier = brier_score_loss(
        y_train,
        probabilities
    )

    prevalence = y_train.mean()

    baseline_probabilities = np.full(
        len(y_train),
        prevalence
    )

    baseline_brier = brier_score_loss(
        y_train,
        baseline_probabilities
    )

    brier_skill_score = (
        1 - model_brier / baseline_brier
    )

    print("\nCalibration Metrics")
    print("-------------------")

    print(
        f"Observed default rate:      "
        f"{prevalence:.4f}"
    )

    print(
        f"Model Brier Score:          "
        f"{model_brier:.4f}"
    )

    print(
        f"Naive Baseline Brier Score: "
        f"{baseline_brier:.4f}"
    )

    print(
        f"Brier Skill Score:          "
        f"{brier_skill_score:.4f}"
    )

    # -----------------------------
    # Calibration table
    # -----------------------------

    calibration_table = create_calibration_table(
        y_train,
        probabilities
    )

    output_path = (
        REPORTS_DIR /
        "calibration_table_v2.csv"
    )

    calibration_table.to_csv(
        output_path,
        index=False
    )

    print("\nProbability Calibration by Decile")
    print("----------------------------------")

    display_table = calibration_table[
        [
            "observations",
            "mean_predicted_probability",
            "observed_default_rate"
        ]
    ]

    print(
        display_table
        .round(4)
        .to_string(index=False)
    )

    # -----------------------------
    # Calibration curve
    # -----------------------------

    plt.figure(figsize=(7, 6))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.plot(
        calibration_table[
            "mean_predicted_probability"
        ],
        calibration_table[
            "observed_default_rate"
        ],
        marker="o",
        label="Tuned Random Forest"
    )

    plt.xlabel("Mean Predicted Default Probability")
    plt.ylabel("Observed Default Rate")

    plt.title(
        "Random Forest Probability Calibration"
    )

    plt.legend()
    plt.tight_layout()

    figure_path = (
        FIGURES_DIR /
        "calibration_curve_v2.png"
    )

    plt.savefig(
        figure_path,
        dpi=300
    )

    plt.close()

    print(
        f"\nSaved calibration table to: "
        f"{output_path}"
    )

    print(
        f"Saved calibration curve to: "
        f"{figure_path}"
    )

    print(
        "\nThe final 6,000-row test set "
        "remains untouched."
    )


if __name__ == "__main__":
    main()