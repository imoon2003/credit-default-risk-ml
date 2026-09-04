import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from data_split import (
    load_data,
    create_train_test_split,
    RANDOM_STATE
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

CV_FOLDS = 5


def build_tuned_model():
    """
    Best Random Forest configuration identified by
    RandomizedSearchCV on the training data.
    """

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


def evaluate_threshold(y_true, probabilities, threshold):
    """
    Convert predicted probabilities to class predictions
    and calculate classification metrics.
    """

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions
    ).ravel()

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            predictions
        ),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0
        ),
        "recall": recall_score(
            y_true,
            predictions
        ),
        "f1": f1_score(
            y_true,
            predictions
        ),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp
    }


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
        "using 5-fold cross-validation..."
    )

    oof_probabilities = cross_val_predict(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    print(
        "OOF probabilities generated. "
        "Each prediction came from a model that did not "
        "train on that observation."
    )

    # Evaluate thresholds from 0.05 to 0.61
    thresholds = np.arange(
        0.05,
        0.61,
        0.01
    )

    results = []

    for threshold in thresholds:

        metrics = evaluate_threshold(
            y_train,
            oof_probabilities,
            threshold
        )

        results.append(metrics)

    results_df = pd.DataFrame(results)

    output_path = (
        REPORTS_DIR /
        "threshold_analysis_v2.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\nThreshold Analysis")
    print("------------------")

    display_columns = [
        "threshold",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "false_positives",
        "false_negatives"
    ]

    print(
        results_df[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # Find threshold producing maximum F1.
    # This is a diagnostic, NOT automatically the final
    # business threshold.
    best_f1_row = results_df.loc[
        results_df["f1"].idxmax()
    ]

    print("\nBest F1 threshold")
    print("-----------------")

    print(
        f"Threshold:          "
        f"{best_f1_row['threshold']:.3f}"
    )

    print(
        f"Precision:          "
        f"{best_f1_row['precision']:.4f}"
    )

    print(
        f"Recall:             "
        f"{best_f1_row['recall']:.4f}"
    )

    print(
        f"F1:                 "
        f"{best_f1_row['f1']:.4f}"
    )

    print(
        f"Balanced Accuracy:  "
        f"{best_f1_row['balanced_accuracy']:.4f}"
    )

    print(
        f"False Positives:    "
        f"{int(best_f1_row['false_positives']):,}"
    )

    print(
        f"False Negatives:    "
        f"{int(best_f1_row['false_negatives']):,}"
    )

    print(
        f"\nSaved threshold results to: "
        f"{output_path}"
    )

    print(
        "\nIMPORTANT: This threshold analysis used "
        "out-of-fold predictions from the training set."
    )

    print(
        "The 6,000-row final test set remains untouched."
    )


if __name__ == "__main__":
    main()