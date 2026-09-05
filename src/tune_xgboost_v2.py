import pandas as pd
import joblib
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    RandomizedSearchCV,
    cross_validate
)

from xgboost import XGBClassifier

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
N_ITER = 20


SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision"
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
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=RANDOM_STATE,
                    n_jobs=1
                )
            )
        ]
    )


def build_parameter_space():

    return {
        "classifier__n_estimators": [
            200, 300, 400, 500
        ],
        "classifier__max_depth": [
            3, 4, 5, 6
        ],
        "classifier__learning_rate": [
            0.02, 0.05, 0.10
        ],
        "classifier__subsample": [
            0.8, 0.9, 1.0
        ],
        "classifier__colsample_bytree": [
            0.8, 0.9, 1.0
        ],
        "classifier__min_child_weight": [
            1, 3, 5
        ],
        "classifier__gamma": [
            0, 0.1, 0.3
        ],
        "classifier__reg_lambda": [
            1, 5, 10
        ],
        "classifier__scale_pos_weight": [
            1.0,
            2.0,
            3.5
        ]
    }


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
        n_jobs=2,
        return_train_score=False
    )

    summary = {}

    for metric in SCORING:

        values = scores[
            f"test_{metric}"
        ]

        summary[
            f"{metric}_mean"
        ] = values.mean()

        summary[
            f"{metric}_std"
        ] = values.std()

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

    pipeline = build_pipeline(
        X_train
    )

    parameter_space = (
        build_parameter_space()
    )

    print(
        f"\nRunning XGBoost RandomizedSearchCV "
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
        n_jobs=2,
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

    search_results = pd.DataFrame(
        search.cv_results_
    )

    search_results = (
        search_results
        .sort_values(
            by="rank_test_score"
        )
    )

    search_results.to_csv(
        REPORTS_DIR /
        "xgboost_search_results_v2.csv",
        index=False
    )

    print(
        "\nEvaluating selected XGBoost "
        "configuration with 5-fold CV..."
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
                    "Tuned XGBoost V2",
                **cv_summary
            }
        ]
    )

    summary_df.to_csv(
        REPORTS_DIR /
        "tuned_xgboost_v2_cv_metrics.csv",
        index=False
    )

    print(
        "\nTuned XGBoost V2 CV Results"
    )

    print(
        "----------------------------"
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

    model_path = (
        MODELS_DIR /
        "tuned_xgboost_v2.pkl"
    )

    joblib.dump(
        best_model,
        model_path
    )

    print(
        f"\nSaved XGBoost pipeline to:\n"
        f"{model_path}"
    )

    print(
        "\nIMPORTANT: The final "
        "6,000-row test set remains untouched."
    )


if __name__ == "__main__":
    main()