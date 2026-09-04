import pandas as pd
import joblib
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    RandomizedSearchCV,
    cross_validate
)

try:
    from .data_split import (
        load_data,
        create_train_test_split,
        RANDOM_STATE
    )
    from .feature_preprocessing import (
        build_tree_preprocessor
    )
except ImportError:
    from data_split import (
        load_data,
        create_train_test_split,
        RANDOM_STATE
    )
    from feature_preprocessing import (
        build_tree_preprocessor
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

CV_FOLDS = 5
N_ITER = 30


SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision"
}


def build_parameter_space():
    """
    Random Forest hyperparameter search space.

    Because Random Forest is inside a Pipeline, classifier
    parameters use the classifier__ prefix.
    """

    return {
        "classifier__n_estimators": [
            200, 300, 400, 500
        ],
        "classifier__max_depth": [
            None, 8, 12, 16, 20
        ],
        "classifier__min_samples_split": [
            2, 5, 10, 20
        ],
        "classifier__min_samples_leaf": [
            1, 2, 5, 10
        ],
        "classifier__max_features": [
            "sqrt", "log2", 0.5
        ],
        "classifier__class_weight": [
            None,
            "balanced",
            "balanced_subsample"
        ]
    }


def build_pipeline(X_train):

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_tree_preprocessor(X_train)
            ),
            (
                "classifier",
                RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    n_jobs=1
                )
            )
        ]
    )


def summarize_cv_scores(
    model,
    X_train,
    y_train,
    cv
):

    scores = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=SCORING,
        n_jobs=-1,
        return_train_score=False
    )

    summary = {}

    for metric in SCORING:

        values = scores[f"test_{metric}"]

        summary[f"{metric}_mean"] = (
            values.mean()
        )

        summary[f"{metric}_std"] = (
            values.std()
        )

    return summary


def main():

    print("Loading processed dataset...")
    df = load_data()

    print(
        "Creating permanent train/test split "
        "with cleaned categorical codes..."
    )

    X_train, X_test, y_train, y_test = (
        create_train_test_split(df)
    )

    print(
        f"\nTraining rows available for tuning: "
        f"{len(X_train):,}"
    )

    print(
        f"Final test rows held out: "
        f"{len(X_test):,}"
    )

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    pipeline = build_pipeline(X_train)

    parameter_space = build_parameter_space()

    print(
        f"\nRunning RandomizedSearchCV "
        f"({N_ITER} candidates x "
        f"{CV_FOLDS} folds)..."
    )

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_space,
        n_iter=N_ITER,
        scoring="average_precision",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        return_train_score=False,
        refit=True
    )

    search.fit(
        X_train,
        y_train
    )

    print("\nBest hyperparameters:")
    print("---------------------")

    for parameter, value in (
        search.best_params_.items()
    ):

        clean_name = parameter.replace(
            "classifier__",
            ""
        )

        print(
            f"{clean_name}: {value}"
        )

    print(
        f"\nBest CV Average Precision "
        f"from search: "
        f"{search.best_score_:.4f}"
    )

    # Save search results

    search_results = pd.DataFrame(
        search.cv_results_
    )

    search_results = (
        search_results
        .sort_values(
            by="rank_test_score"
        )
    )

    output_columns = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "param_classifier__n_estimators",
        "param_classifier__max_depth",
        "param_classifier__min_samples_split",
        "param_classifier__min_samples_leaf",
        "param_classifier__max_features",
        "param_classifier__class_weight"
    ]

    search_results[
        output_columns
    ].to_csv(
        REPORTS_DIR /
        "random_forest_search_results_v2_encoded.csv",
        index=False
    )

    # Development CV metrics for chosen configuration

    print(
        "\nEvaluating selected configuration "
        "across development CV folds..."
    )

    best_model = (
        search.best_estimator_
    )

    cv_summary = summarize_cv_scores(
        best_model,
        X_train,
        y_train,
        cv
    )

    summary_df = pd.DataFrame(
        [
            {
                "model":
                    "Tuned Random Forest V2 Encoded",
                **cv_summary
            }
        ]
    )

    summary_df.to_csv(
        REPORTS_DIR /
        "tuned_random_forest_v2_encoded_cv_metrics.csv",
        index=False
    )

    print(
        "\nTuned Random Forest V2 "
        "Encoded CV Results"
    )

    print(
        "-------------------------------------"
    )

    for metric in SCORING:

        mean_value = (
            cv_summary[
                f"{metric}_mean"
            ]
        )

        std_value = (
            cv_summary[
                f"{metric}_std"
            ]
        )

        print(
            f"{metric:20s}: "
            f"{mean_value:.4f} "
            f"± {std_value:.4f}"
        )

    # Refit pipeline is already trained on
    # all 24,000 training observations.

    model_path = (
        MODELS_DIR /
        "tuned_random_forest_v2_encoded.pkl"
    )

    joblib.dump(
        best_model,
        model_path
    )

    print(
        f"\nSaved full preprocessing + "
        f"model pipeline to:\n"
        f"{model_path}"
    )

    print(
        "\nIMPORTANT: The final 6,000-row "
        "test set remains untouched."
    )


if __name__ == "__main__":
    main()