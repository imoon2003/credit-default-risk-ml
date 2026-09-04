import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

try:
    from .data_split import (
        load_data,
        create_train_test_split,
        RANDOM_STATE
    )
    from .feature_preprocessing import (
        build_tree_preprocessor,
        build_logistic_preprocessor
    )
except ImportError:
    from data_split import (
        load_data,
        create_train_test_split,
        RANDOM_STATE
    )
    from feature_preprocessing import (
        build_tree_preprocessor,
        build_logistic_preprocessor
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

CV_FOLDS = 5


SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision"
}


def build_models(X_train):
    """
    Build baseline models using appropriate feature preprocessing.
    """

    logistic_model = Pipeline(
        steps=[
            (
                "preprocessor",
                build_logistic_preprocessor(X_train)
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE
                )
            )
        ]
    )

    random_forest_model = Pipeline(
        steps=[
            (
                "preprocessor",
                build_tree_preprocessor(X_train)
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                    n_jobs=1
                )
            )
        ]
    )

    return {
        "Logistic Regression": logistic_model,
        "Random Forest": random_forest_model
    }


def evaluate_model_cv(model, X_train, y_train, cv):
    """
    Evaluate one model using stratified cross-validation.
    """

    scores = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=SCORING,
        n_jobs=-1,
        return_train_score=False
    )

    results = {}

    for metric_name in SCORING:
        values = scores[f"test_{metric_name}"]

        results[f"{metric_name}_mean"] = values.mean()
        results[f"{metric_name}_std"] = values.std()

    return results


def main():

    print("Loading processed dataset...")
    df = load_data()

    print(
        "Creating permanent train/test split "
        "with cleaned categorical codes..."
    )

    X_train, X_test, y_train, y_test = create_train_test_split(df)

    print(f"\nTraining rows used for CV: {len(X_train):,}")
    print(f"Final test rows held out: {len(X_test):,}")

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    models = build_models(X_train)

    all_results = []

    for model_name, model in models.items():

        print(
            f"\nRunning {CV_FOLDS}-fold CV: "
            f"{model_name}..."
        )

        metrics = evaluate_model_cv(
            model,
            X_train,
            y_train,
            cv
        )

        metrics["model"] = model_name

        all_results.append(metrics)

    results_df = pd.DataFrame(all_results)

    column_order = [
        "model",
        "accuracy_mean",
        "accuracy_std",
        "balanced_accuracy_mean",
        "balanced_accuracy_std",
        "precision_mean",
        "precision_std",
        "recall_mean",
        "recall_std",
        "f1_mean",
        "f1_std",
        "roc_auc_mean",
        "roc_auc_std",
        "average_precision_mean",
        "average_precision_std"
    ]

    results_df = results_df[column_order]

    output_path = (
        REPORTS_DIR /
        "cv_baseline_metrics_v2_encoded.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\n5-Fold Cross-Validation Results")
    print("-------------------------------")

    print(
        results_df
        .round(4)
        .to_string(index=False)
    )

    print(
        f"\nSaved results to: "
        f"{output_path}"
    )

    print(
        "\nFinal test set remains untouched."
    )


if __name__ == "__main__":
    main()