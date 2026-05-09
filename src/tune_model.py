import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "credit_default_cleaned.csv"
MODELS_DIR = PROJECT_ROOT / "models"
IMAGES_DIR = PROJECT_ROOT / "images"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODELS_DIR.mkdir(exist_ok=True)
IMAGES_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)


def load_data():
    """Load cleaned dataset and split into train/test sets."""
    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["default_next_month"])
    y = df["default_next_month"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def train_tuned_random_forest(X_train, y_train):
    """
    Train a recall-focused Random Forest model.

    class_weight='balanced' helps the model pay more attention to the minority class:
    customers who defaulted.
    """
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    return model


def calculate_metrics(y_test, y_proba, threshold):
    """Calculate metrics using a custom probability threshold."""
    y_pred = (y_proba >= threshold).astype(int)

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba)
    }


def threshold_analysis(y_test, y_proba):
    """Evaluate model performance across different classification thresholds."""
    thresholds = np.arange(0.25, 0.76, 0.05)

    results = [
        calculate_metrics(y_test, y_proba, round(threshold, 2))
        for threshold in thresholds
    ]

    threshold_df = pd.DataFrame(results)

    # Choose the threshold with the best F1-score
    best_row = threshold_df.loc[threshold_df["f1_score"].idxmax()]

    return threshold_df, best_row


def save_confusion_matrix(y_test, y_proba, threshold):
    """Save confusion matrix for tuned model at selected threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        xticklabels=["Predicted 0", "Predicted 1"],
        yticklabels=["Actual 0", "Actual 1"]
    )

    plt.title(f"Tuned Random Forest Confusion Matrix\nThreshold = {threshold:.2f}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(
        IMAGES_DIR / "confusion_matrix_tuned_random_forest.png",
        bbox_inches="tight",
        dpi=300
    )
    plt.close()


def save_precision_recall_curve(y_test, y_proba):
    """Save precision-recall curve."""
    precision, recall, _ = precision_recall_curve(y_test, y_proba)

    plt.figure(figsize=(8, 5))
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve - Tuned Random Forest")
    plt.tight_layout()
    plt.savefig(
        IMAGES_DIR / "precision_recall_curve_tuned_random_forest.png",
        bbox_inches="tight",
        dpi=300
    )
    plt.close()


def save_feature_importance(model, feature_names):
    """Save feature importance for tuned Random Forest model."""
    feature_importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    }).sort_values(by="importance", ascending=False).head(10)

    feature_importance_df.to_csv(
        REPORTS_DIR / "tuned_feature_importance.csv",
        index=False
    )

    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=feature_importance_df,
        x="importance",
        y="feature"
    )
    plt.title("Top 10 Feature Importances - Tuned Random Forest")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(
        IMAGES_DIR / "feature_importance_tuned_random_forest.png",
        bbox_inches="tight",
        dpi=300
    )
    plt.close()


def main():
    print("Loading data...")
    X_train, X_test, y_train, y_test = load_data()

    print("Training tuned Random Forest model...")
    tuned_model = train_tuned_random_forest(X_train, y_train)

    print("Generating predictions...")
    y_proba = tuned_model.predict_proba(X_test)[:, 1]

    print("Running threshold analysis...")
    threshold_df, best_row = threshold_analysis(y_test, y_proba)

    print("Saving model and reports...")
    joblib.dump(tuned_model, MODELS_DIR / "tuned_random_forest_model.pkl")
    threshold_df.to_csv(REPORTS_DIR / "threshold_analysis.csv", index=False)

    save_confusion_matrix(y_test, y_proba, best_row["threshold"])
    save_precision_recall_curve(y_test, y_proba)
    save_feature_importance(tuned_model, X_test.columns)

    print("\nTuned Random Forest Metrics by Threshold:")
    print(threshold_df.round(4))

    print("\nBest Threshold Based on F1-score:")
    print(best_row.round(4))

    print("\nTuning complete.")


if __name__ == "__main__":
    main()