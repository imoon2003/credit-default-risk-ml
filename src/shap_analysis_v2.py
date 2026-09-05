import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold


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


# --------------------------------------------------
# Project paths
# --------------------------------------------------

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


# --------------------------------------------------
# Settings
# --------------------------------------------------

THRESHOLD = 0.26
CV_FOLDS = 5
GLOBAL_SAMPLE_SIZE = 500


# --------------------------------------------------
# SHAP helper functions
# --------------------------------------------------

def get_class_1_shap_values(shap_values):
    """
    Extract SHAP values for class 1 = default.

    Supports several SHAP output formats.
    """

    if isinstance(shap_values, list):
        return shap_values[1]

    if (
        isinstance(shap_values, np.ndarray)
        and shap_values.ndim == 3
    ):

        # samples x features x classes
        if shap_values.shape[2] == 2:
            return shap_values[:, :, 1]

        # classes x samples x features
        if shap_values.shape[0] == 2:
            return shap_values[1, :, :]

    return shap_values


def get_class_1_expected_value(explainer):
    """
    Extract the SHAP base value for class 1.
    """

    expected_value = explainer.expected_value

    if isinstance(
        expected_value,
        (list, np.ndarray)
    ):

        if len(expected_value) == 2:
            return expected_value[1]

    return expected_value


def clean_feature_names(feature_names):
    """
    Remove ColumnTransformer prefixes to make
    SHAP plots easier to read.
    """

    cleaned = []

    for name in feature_names:

        name = str(name)

        name = name.replace(
            "categorical__",
            ""
        )

        name = name.replace(
            "numeric__",
            ""
        )

        cleaned.append(name)

    return cleaned


def get_transformed_components(pipeline):
    """
    Return the fitted preprocessor,
    classifier, and transformed feature names.
    """

    preprocessor = (
        pipeline.named_steps[
            "preprocessor"
        ]
    )

    classifier = (
        pipeline.named_steps[
            "classifier"
        ]
    )

    feature_names = (
        preprocessor
        .get_feature_names_out()
    )

    feature_names = clean_feature_names(
        feature_names
    )

    return (
        preprocessor,
        classifier,
        feature_names
    )


# --------------------------------------------------
# Global SHAP
# --------------------------------------------------

def run_global_shap(
    pipeline,
    X_dev
):
    """
    Explain overall feature importance for
    the final fitted Random Forest pipeline.
    """

    print(
        "\nRunning global SHAP analysis..."
    )

    sample_size = min(
        GLOBAL_SAMPLE_SIZE,
        len(X_dev)
    )

    X_sample = X_dev.sample(
        n=sample_size,
        random_state=RANDOM_STATE
    )

    (
        preprocessor,
        classifier,
        feature_names
    ) = get_transformed_components(
        pipeline
    )

    X_transformed = (
        preprocessor.transform(
            X_sample
        )
    )

    explainer = shap.TreeExplainer(
        classifier
    )

    shap_values = (
        explainer.shap_values(
            X_transformed
        )
    )

    shap_values_class_1 = (
        get_class_1_shap_values(
            shap_values
        )
    )

    # ----------------------------------------------
    # Global SHAP summary plot
    # ----------------------------------------------

    print(
        "Saving global SHAP summary plot..."
    )

    plt.figure()

    shap.summary_plot(
        shap_values_class_1,
        X_transformed,
        feature_names=feature_names,
        max_display=15,
        show=False
    )

    plt.title(
        "SHAP Summary - Random Forest V2"
    )

    plt.tight_layout()

    summary_path = (
        FIGURES_DIR
        / "shap_summary_random_forest_v2.png"
    )

    plt.savefig(
        summary_path,
        bbox_inches="tight",
        dpi=300
    )

    plt.close()

    # ----------------------------------------------
    # Mean absolute SHAP importance
    # ----------------------------------------------

    shap_importance = pd.DataFrame(
        {
            "feature":
                feature_names,

            "mean_abs_shap":
                np.abs(
                    shap_values_class_1
                ).mean(axis=0)
        }
    )

    shap_importance = (
        shap_importance
        .sort_values(
            by="mean_abs_shap",
            ascending=False
        )
    )

    importance_path = (
        REPORTS_DIR
        / "shap_feature_importance_v2.csv"
    )

    shap_importance.to_csv(
        importance_path,
        index=False
    )

    # ----------------------------------------------
    # Feature importance bar chart
    # ----------------------------------------------

    top_features = (
        shap_importance
        .head(15)
        .sort_values(
            by="mean_abs_shap"
        )
    )

    plt.figure(
        figsize=(8, 6)
    )

    plt.barh(
        top_features["feature"],
        top_features["mean_abs_shap"]
    )

    plt.xlabel(
        "Mean Absolute SHAP Value"
    )

    plt.ylabel(
        "Feature"
    )

    plt.title(
        "Top SHAP Feature Importances - Random Forest V2"
    )

    plt.tight_layout()

    bar_path = (
        FIGURES_DIR
        / "shap_feature_importance_v2.png"
    )

    plt.savefig(
        bar_path,
        bbox_inches="tight",
        dpi=300
    )

    plt.close()

    print(
        "\nTop 15 Global SHAP Features"
    )

    print(
        "---------------------------"
    )

    print(
        shap_importance
        .head(15)
        .round(4)
        .to_string(index=False)
    )

    print(
        f"\nSaved global SHAP results to:"
        f"\n{importance_path}"
        f"\n{summary_path}"
        f"\n{bar_path}"
    )


# --------------------------------------------------
# Out-of-fold predictions
# --------------------------------------------------

def generate_oof_predictions(
    pipeline,
    X_dev,
    y_dev
):
    """
    Generate OOF probabilities manually so we
    retain the model corresponding to each fold.

    This allows local SHAP explanations to use
    models that did not train on the explained row.
    """

    print(
        "\nGenerating 5-fold out-of-fold "
        "predictions for local SHAP cases..."
    )

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    probabilities = np.zeros(
        len(X_dev)
    )

    fold_assignment = np.zeros(
        len(X_dev),
        dtype=int
    )

    fold_models = {}

    for fold_number, (
        train_indices,
        validation_indices
    ) in enumerate(
        cv.split(
            X_dev,
            y_dev
        ),
        start=1
    ):

        print(
            f"Training fold "
            f"{fold_number}/{CV_FOLDS}..."
        )

        fold_model = clone(
            pipeline
        )

        fold_model.fit(
            X_dev.iloc[
                train_indices
            ],
            y_dev.iloc[
                train_indices
            ]
        )

        fold_probabilities = (
            fold_model.predict_proba(
                X_dev.iloc[
                    validation_indices
                ]
            )[:, 1]
        )

        probabilities[
            validation_indices
        ] = fold_probabilities

        fold_assignment[
            validation_indices
        ] = fold_number

        fold_models[
            fold_number
        ] = fold_model

    return (
        probabilities,
        fold_assignment,
        fold_models
    )


# --------------------------------------------------
# Select local cases
# --------------------------------------------------

def select_local_cases(
    y_dev,
    probabilities,
    fold_assignment
):
    """
    Select three development examples:

    1. High-risk true positive
    2. Representative false positive
    3. Representative false negative
    """

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    cases = pd.DataFrame(
        {
            "row_index":
                np.arange(
                    len(y_dev)
                ),

            "actual":
                y_dev.values,

            "probability":
                probabilities,

            "prediction":
                predictions,

            "fold":
                fold_assignment
        }
    )

    # ----------------------------------------------
    # True positive:
    # highest-risk correctly detected default
    # ----------------------------------------------

    true_positives = cases[
        (cases["actual"] == 1)
        &
        (cases["prediction"] == 1)
    ]

    tp_case = (
        true_positives
        .sort_values(
            "probability",
            ascending=False
        )
        .iloc[0]
    )

    # ----------------------------------------------
    # False positive:
    # choose case nearest median FP probability
    # ----------------------------------------------

    false_positives = cases[
        (cases["actual"] == 0)
        &
        (cases["prediction"] == 1)
    ].copy()

    fp_median = (
        false_positives[
            "probability"
        ]
        .median()
    )

    false_positives[
        "distance_from_median"
    ] = np.abs(
        false_positives[
            "probability"
        ]
        - fp_median
    )

    fp_case = (
        false_positives
        .sort_values(
            "distance_from_median"
        )
        .iloc[0]
    )

    # ----------------------------------------------
    # False negative:
    # choose case nearest median FN probability
    # ----------------------------------------------

    false_negatives = cases[
        (cases["actual"] == 1)
        &
        (cases["prediction"] == 0)
    ].copy()

    fn_median = (
        false_negatives[
            "probability"
        ]
        .median()
    )

    false_negatives[
        "distance_from_median"
    ] = np.abs(
        false_negatives[
            "probability"
        ]
        - fn_median
    )

    fn_case = (
        false_negatives
        .sort_values(
            "distance_from_median"
        )
        .iloc[0]
    )

    selected = pd.DataFrame(
        [
            {
                "case_type":
                    "true_positive_high_risk",

                **tp_case[
                    [
                        "row_index",
                        "actual",
                        "probability",
                        "prediction",
                        "fold"
                    ]
                ].to_dict()
            },

            {
                "case_type":
                    "false_positive",

                **fp_case[
                    [
                        "row_index",
                        "actual",
                        "probability",
                        "prediction",
                        "fold"
                    ]
                ].to_dict()
            },

            {
                "case_type":
                    "false_negative",

                **fn_case[
                    [
                        "row_index",
                        "actual",
                        "probability",
                        "prediction",
                        "fold"
                    ]
                ].to_dict()
            }
        ]
    )

    return selected


# --------------------------------------------------
# Local SHAP
# --------------------------------------------------

def explain_local_case(
    X_dev,
    case,
    fold_models
):
    """
    Explain one observation using the model
    from the CV fold in which that observation
    was held out.
    """

    row_index = int(
        case["row_index"]
    )

    fold_number = int(
        case["fold"]
    )

    case_type = (
        case["case_type"]
    )

    pipeline = (
        fold_models[
            fold_number
        ]
    )

    (
        preprocessor,
        classifier,
        feature_names
    ) = get_transformed_components(
        pipeline
    )

    X_case = X_dev.iloc[
        [row_index]
    ]

    X_transformed = (
        preprocessor.transform(
            X_case
        )
    )

    explainer = shap.TreeExplainer(
        classifier
    )

    shap_values = (
        explainer.shap_values(
            X_transformed
        )
    )

    class_1_values = (
        get_class_1_shap_values(
            shap_values
        )
    )

    base_value = (
        get_class_1_expected_value(
            explainer
        )
    )

    explanation = shap.Explanation(
        values=class_1_values[0],
        base_values=base_value,
        data=X_transformed[0],
        feature_names=feature_names
    )

    print(
        f"\nCreating local explanation:"
        f" {case_type}"
    )

    print(
        f"OOF probability: "
        f"{case['probability']:.4f}"
    )

    print(
        f"Actual class: "
        f"{int(case['actual'])}"
    )

    print(
        f"Predicted class at "
        f"{THRESHOLD:.2f}: "
        f"{int(case['prediction'])}"
    )

    print(
        f"Explained using CV fold: "
        f"{fold_number}"
    )

    shap.plots.waterfall(
        explanation,
        max_display=12,
        show=False
    )

    plt.title(
        f"{case_type.replace('_', ' ').title()}\n"
        f"OOF Probability = "
        f"{case['probability']:.3f}, "
        f"Threshold = {THRESHOLD:.2f}"
    )

    plt.tight_layout()

    output_path = (
        FIGURES_DIR
        / f"shap_local_{case_type}_v2.png"
    )

    plt.savefig(
        output_path,
        bbox_inches="tight",
        dpi=300
    )

    plt.close()

    return output_path


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print(
        "Loading processed dataset..."
    )

    df = load_data()

    print(
        "Creating permanent train/test split..."
    )

    (
        X_train,
        X_test,
        y_train,
        y_test
    ) = create_train_test_split(
        df
    )

    # Reset development indices so OOF
    # row positions remain consistent.
    X_dev = (
        X_train
        .reset_index(drop=True)
    )

    y_dev = (
        y_train
        .reset_index(drop=True)
    )

    print(
        f"\nDevelopment rows: "
        f"{len(X_dev):,}"
    )

    print(
        f"Final test rows held out: "
        f"{len(X_test):,}"
    )

    print(
        "\nLoading final Random Forest "
        "V2 pipeline..."
    )

    final_pipeline = joblib.load(
        MODEL_PATH
    )

    # ----------------------------------------------
    # Global SHAP
    # ----------------------------------------------

    run_global_shap(
        final_pipeline,
        X_dev
    )

    # ----------------------------------------------
    # OOF predictions
    # ----------------------------------------------

    (
        probabilities,
        fold_assignment,
        fold_models
    ) = generate_oof_predictions(
        final_pipeline,
        X_dev,
        y_dev
    )

    # ----------------------------------------------
    # Select local cases
    # ----------------------------------------------

    selected_cases = (
        select_local_cases(
            y_dev,
            probabilities,
            fold_assignment
        )
    )

    print(
        "\nSelected Local SHAP Cases"
    )

    print(
        "-------------------------"
    )

    print(
        selected_cases
        .round(4)
        .to_string(index=False)
    )

    cases_path = (
        REPORTS_DIR
        / "shap_local_cases_v2.csv"
    )

    selected_cases.to_csv(
        cases_path,
        index=False
    )

    # ----------------------------------------------
    # Local SHAP waterfalls
    # ----------------------------------------------

    local_paths = []

    for _, case in (
        selected_cases.iterrows()
    ):

        output_path = (
            explain_local_case(
                X_dev,
                case,
                fold_models
            )
        )

        local_paths.append(
            output_path
        )

    print(
        "\nLocal SHAP plots saved:"
    )

    for path in local_paths:
        print(path)

    print(
        f"\nSelected case details saved to:"
        f"\n{cases_path}"
    )

    print(
        "\nIMPORTANT: All local cases were "
        "evaluated out-of-fold."
    )

    print(
        "Each explained observation was "
        "not used to train the model that "
        "generated its OOF prediction."
    )

    print(
        "\nThe final 6,000-row test set "
        "remains untouched."
    )

    print(
        "\nSHAP V2 analysis complete."
    )


if __name__ == "__main__":
    main()