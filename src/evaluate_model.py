import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "credit_default_cleaned.csv"
MODELS_DIR = PROJECT_ROOT / "models"
IMAGES_DIR = PROJECT_ROOT / "images"
REPORTS_DIR = PROJECT_ROOT / "reports"

LOGISTIC_MODEL_PATH = MODELS_DIR / "logistic_regression_model.pkl"
RANDOM_FOREST_MODEL_PATH = MODELS_DIR / "random_forest_model.pkl"

IMAGES_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)


def load_data():
    """Load cleaned dataset and split into features and target."""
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


def load_models():
    """Load saved models."""
    logistic_model = joblib.load(LOGISTIC_MODEL_PATH)
    random_forest_model = joblib.load(RANDOM_FOREST_MODEL_PATH)

    return logistic_model, random_forest_model


def evaluate_model(model, X_test, y_test, model_name):
    """Calculate key classification metrics."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba)
    }

    report = classification_report(y_test, y_pred)

    return metrics, report, y_pred, y_proba


def save_confusion_matrix(y_test, y_pred, model_name, file_name):
    """Save confusion matrix heatmap."""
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
    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / file_name, bbox_inches="tight", dpi=300)
    plt.close()


def save_roc_curve(y_test, logistic_proba, random_forest_proba):
    """Save ROC curve comparison for both models."""
    fpr_log, tpr_log, _ = roc_curve(y_test, logistic_proba)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, random_forest_proba)

    auc_log = roc_auc_score(y_test, logistic_proba)
    auc_rf = roc_auc_score(y_test, random_forest_proba)

    plt.figure(figsize=(8, 5))
    plt.plot(fpr_log, tpr_log, label=f"Logistic Regression (AUC = {auc_log:.2f})")
    plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {auc_rf:.2f})")
    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "roc_curve_comparison.png", bbox_inches="tight", dpi=300)
    plt.close()


def save_feature_importance(random_forest_model, feature_names):
    """Save top 10 Random Forest feature importances."""
    importances = random_forest_model.feature_importances_

    feature_importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False).head(10)

    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=feature_importance_df,
        x="importance",
        y="feature"
    )
    plt.title("Top 10 Feature Importances - Random Forest")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "feature_importance.png", bbox_inches="tight", dpi=300)
    plt.close()

    feature_importance_df.to_csv(
        REPORTS_DIR / "feature_importance.csv",
        index=False
    )


def save_reports(logistic_metrics, rf_metrics, logistic_report, rf_report):
    """Save model metrics and classification reports."""
    metrics_df = pd.DataFrame([logistic_metrics, rf_metrics])
    metrics_df.to_csv(REPORTS_DIR / "model_metrics.csv", index=False)

    with open(REPORTS_DIR / "classification_reports.txt", "w") as file:
        file.write("Logistic Regression Classification Report\n")
        file.write("----------------------------------------\n")
        file.write(logistic_report)
        file.write("\n\n")

        file.write("Random Forest Classification Report\n")
        file.write("-----------------------------------\n")
        file.write(rf_report)

    print("\nModel Metrics:")
    print(metrics_df.round(4))


def main():
    print("Loading data...")
    X_train, X_test, y_train, y_test = load_data()

    print("Loading models...")
    logistic_model, random_forest_model = load_models()

    print("Evaluating Logistic Regression...")
    logistic_metrics, logistic_report, logistic_pred, logistic_proba = evaluate_model(
        logistic_model,
        X_test,
        y_test,
        "Logistic Regression"
    )

    print("Evaluating Random Forest...")
    rf_metrics, rf_report, rf_pred, rf_proba = evaluate_model(
        random_forest_model,
        X_test,
        y_test,
        "Random Forest"
    )

    print("Saving confusion matrices...")
    save_confusion_matrix(
        y_test,
        logistic_pred,
        "Logistic Regression",
        "confusion_matrix_logistic.png"
    )

    save_confusion_matrix(
        y_test,
        rf_pred,
        "Random Forest",
        "confusion_matrix_random_forest.png"
    )

    print("Saving ROC curve comparison...")
    save_roc_curve(y_test, logistic_proba, rf_proba)

    print("Saving feature importance...")
    save_feature_importance(random_forest_model, X_test.columns)

    print("Saving reports...")
    save_reports(logistic_metrics, rf_metrics, logistic_report, rf_report)

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()