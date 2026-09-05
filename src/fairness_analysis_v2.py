import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict
)
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

try:
    from .data_split import (
        load_data,
        create_train_test_split,
        RANDOM_STATE
    )
except ImportError:
    from data_split import (
        load_data,
        create_train_test_split,
        RANDOM_STATE
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "tuned_random_forest_v2_encoded.pkl"
)

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

THRESHOLD = 0.26
CV_FOLDS = 5


def calculate_group_metrics(
    y_true,
    probabilities,
    threshold
):
    """
    Calculate descriptive classification metrics
    for one subgroup.
    """

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else np.nan
    )

    false_negative_rate = (
        fn / (fn + tp)
        if (fn + tp) > 0
        else np.nan
    )

    return {
        "observations": len(y_true),

        "actual_default_rate":
            y_true.mean(),

        "mean_predicted_probability":
            probabilities.mean(),

        "predicted_positive_rate":
            predictions.mean(),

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

        "false_positive_rate":
            false_positive_rate,

        "false_negative_rate":
            false_negative_rate,

        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn
    }


def analyze_groups(
    development_df,
    group_column
):
    """
    Calculate metrics separately for every value
    in the requested subgroup column.
    """

    results = []

    for group_value, subset in (
        development_df
        .groupby(
            group_column,
            observed=False
        )
    ):

        metrics = calculate_group_metrics(
            subset["actual"],
            subset["probability"],
            THRESHOLD
        )

        results.append(
            {
                "group_variable":
                    group_column,

                "group":
                    str(group_value),

                **metrics
            }
        )

    return results


def main():

    print("Loading processed dataset...")
    df = load_data()

    print(
        "Creating permanent train/test split..."
    )

    X_train, X_test, y_train, y_test = (
        create_train_test_split(df)
    )

    print(
        f"\nTraining rows used for subgroup analysis: "
        f"{len(X_train):,}"
    )

    print(
        f"Final test rows held out: "
        f"{len(X_test):,}"
    )

    print(
        "\nLoading final Random Forest pipeline..."
    )

    model = joblib.load(
        MODEL_PATH
    )

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    print(
        "\nGenerating out-of-fold probabilities..."
    )

    probabilities = cross_val_predict(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=2
    )[:, 1]

    development_df = (
        X_train.copy()
        .reset_index(drop=True)
    )

    development_df["actual"] = (
        y_train
        .reset_index(drop=True)
    )

    development_df["probability"] = (
        probabilities
    )

    # ---------------------------------
    # Age groups
    # ---------------------------------

    development_df["age_group"] = pd.cut(
        development_df["age"],
        bins=[
            0,
            29,
            39,
            49,
            59,
            np.inf
        ],
        labels=[
            "Under 30",
            "30-39",
            "40-49",
            "50-59",
            "60+"
        ]
    )

    # ---------------------------------
    # Analyze sex + age
    # ---------------------------------

    all_results = []

    all_results.extend(
        analyze_groups(
            development_df,
            "sex"
        )
    )

    all_results.extend(
        analyze_groups(
            development_df,
            "age_group"
        )
    )

    results_df = pd.DataFrame(
        all_results
    )

    output_path = (
        REPORTS_DIR
        / "subgroup_performance_v2.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    display_columns = [
        "group_variable",
        "group",
        "observations",
        "actual_default_rate",
        "predicted_positive_rate",
        "precision",
        "recall",
        "f1",
        "false_positive_rate",
        "false_negative_rate"
    ]

    print(
        "\nSubgroup Performance "
        f"at Threshold {THRESHOLD}"
    )

    print(
        "------------------------------------"
    )

    print(
        results_df[
            display_columns
        ]
        .round(4)
        .to_string(index=False)
    )

    print(
        f"\nSaved subgroup results to: "
        f"{output_path}"
    )

    print(
        "\nThese are descriptive development-set "
        "diagnostics, not a determination that "
        "the model is fair or suitable for lending."
    )

    print(
        "\nThe final 6,000-row test set "
        "remains untouched."
    )


if __name__ == "__main__":
    main()