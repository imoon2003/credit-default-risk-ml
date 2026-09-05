import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    ConfusionMatrixDisplay
)

try:
    from .data_split import (
        load_data,
        create_train_test_split
    )
except ImportError:
    from data_split import (
        load_data,
        create_train_test_split
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "tuned_random_forest_v2_encoded.pkl"
)

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

REPORTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

FINAL_THRESHOLD = 0.26


def calculate_metrics(
    y_true,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": threshold,

        "accuracy":
            accuracy_score(
                y_true,
                predictions
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                predictions
            ),

        "precision":
            precision_score(
                y_true,
                predictions,
                zero_division=0
            ),

        "recall":
            recall_score(
                y_true,
                predictions,
                zero_division=0
            ),

        "f1":
            f1_score(
                y_true,
                predictions,
                zero_division=0
            ),

        "roc_auc":
            roc_auc_score(
                y_true,
                probabilities
            ),

        "average_precision":
            average_precision_score(
                y_true,
                probabilities
            ),

        "brier_score":
            brier_score_loss(
                y_true,
                probabilities
            ),

        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    }


def main():

    print(
        "FINAL V2 HOLDOUT EVALUATION"
    )

    print(
        "==========================="
    )

    print(
        "\nLoading dataset and recreating "
        "permanent split..."
    )

    df = load_data()

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = create_train_test_split(
        df
    )

    print(
        f"\nDevelopment rows: "
        f"{len(X_train):,}"
    )

    print(
        f"Final test rows: "
        f"{len(X_test):,}"
    )

    print(
        "\nLoading finalized Random Forest "
        "V2 pipeline..."
    )

    model = joblib.load(
        MODEL_PATH
    )

    print(
        "\nGenerating predictions on the "
        "previously untouched final test set..."
    )

    probabilities = (
        model.predict_proba(
            X_test
        )[:, 1]
    )

    # ----------------------------------------------
    # Final locked threshold
    # ----------------------------------------------

    final_metrics = calculate_metrics(
        y_test,
        probabilities,
        FINAL_THRESHOLD
    )

    # ----------------------------------------------
    # Default .50 only as descriptive benchmark
    # ----------------------------------------------

    default_metrics = calculate_metrics(
        y_test,
        probabilities,
        0.50
    )

    results_df = pd.DataFrame(
        [
            {
                "evaluation":
                    "final_locked_threshold",
                **final_metrics
            },
            {
                "evaluation":
                    "default_0.50_reference",
                **default_metrics
            }
        ]
    )

    output_path = (
        REPORTS_DIR
        / "final_test_metrics_v2.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    # ----------------------------------------------
    # Print final result
    # ----------------------------------------------

    print(
        "\nFinal Test Results "
        f"at Locked Threshold "
        f"{FINAL_THRESHOLD:.2f}"
    )

    print(
        "--------------------------------"
    )

    print(
        f"Accuracy:           "
        f"{final_metrics['accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy:  "
        f"{final_metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Precision:          "
        f"{final_metrics['precision']:.4f}"
    )

    print(
        f"Recall:             "
        f"{final_metrics['recall']:.4f}"
    )

    print(
        f"F1:                 "
        f"{final_metrics['f1']:.4f}"
    )

    print(
        f"ROC-AUC:            "
        f"{final_metrics['roc_auc']:.4f}"
    )

    print(
        f"Average Precision:  "
        f"{final_metrics['average_precision']:.4f}"
    )

    print(
        f"Brier Score:        "
        f"{final_metrics['brier_score']:.4f}"
    )

    print(
        "\nConfusion Matrix Counts"
    )

    print(
        "-----------------------"
    )

    print(
        f"True Negatives:  "
        f"{final_metrics['true_negatives']:,}"
    )

    print(
        f"False Positives: "
        f"{final_metrics['false_positives']:,}"
    )

    print(
        f"False Negatives: "
        f"{final_metrics['false_negatives']:,}"
    )

    print(
        f"True Positives:  "
        f"{final_metrics['true_positives']:,}"
    )

    # ----------------------------------------------
    # Save confusion matrix
    # ----------------------------------------------

    predictions = (
        probabilities >= FINAL_THRESHOLD
    ).astype(int)

    cm = confusion_matrix(
        y_test,
        predictions
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "No Default",
            "Default"
        ]
    )

    display.plot(
        values_format="d"
    )

    plt.title(
        "Final Holdout Confusion Matrix "
        "- Random Forest V2"
    )

    plt.tight_layout()

    figure_path = (
        FIGURES_DIR
        / "final_test_confusion_matrix_v2.png"
    )

    plt.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ----------------------------------------------
    # Save individual final predictions
    # ----------------------------------------------

    predictions_df = pd.DataFrame(
        {
            "actual":
                y_test.reset_index(
                    drop=True
                ),

            "predicted_probability":
                probabilities,

            "predicted_class":
                predictions
        }
    )

    predictions_path = (
        REPORTS_DIR
        / "final_test_predictions_v2.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    print(
        f"\nSaved final metrics to:"
        f"\n{output_path}"
    )

    print(
        f"\nSaved confusion matrix to:"
        f"\n{figure_path}"
    )

    print(
        f"\nSaved final predictions to:"
        f"\n{predictions_path}"
    )

    print(
        "\nFINAL HOLDOUT EVALUATION COMPLETE."
    )

    print(
        "\nThe test set has now been used. "
        "Do not use these results to retune "
        "the model or threshold."
    )


if __name__ == "__main__":
    main()