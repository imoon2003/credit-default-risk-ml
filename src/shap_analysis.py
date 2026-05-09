import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "credit_default_cleaned.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "tuned_random_forest_model.pkl"
IMAGES_DIR = PROJECT_ROOT / "images"
REPORTS_DIR = PROJECT_ROOT / "reports"

IMAGES_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)


def load_test_data():
    """Load cleaned data and recreate the same test split used in modeling."""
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

    return X_test, y_test


def get_class_1_shap_values(shap_values):
    """
    Extract SHAP values for class 1.

    For this project:
    0 = no default
    1 = default

    We want class 1 because we care about explaining default risk.
    """
    if isinstance(shap_values, list):
        return shap_values[1]

    if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        # Common SHAP format: samples x features x classes
        if shap_values.shape[2] == 2:
            return shap_values[:, :, 1]

        # Alternative format: classes x samples x features
        if shap_values.shape[0] == 2:
            return shap_values[1, :, :]

    return shap_values


def main():
    print("Loading test data...")
    X_test, y_test = load_test_data()

    print("Loading tuned Random Forest model...")
    model = joblib.load(MODEL_PATH)

    # Use a sample so SHAP runs faster
    sample_size = min(500, len(X_test))
    X_sample = X_test.sample(n=sample_size, random_state=42)

    print(f"Running SHAP analysis on {sample_size} test rows...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    shap_values_class_1 = get_class_1_shap_values(shap_values)

    print("Saving SHAP summary plot...")
    plt.figure()
    shap.summary_plot(
        shap_values_class_1,
        X_sample,
        show=False,
        max_display=10
    )
    plt.title("SHAP Summary Plot - Tuned Random Forest")
    plt.tight_layout()
    plt.savefig(
        IMAGES_DIR / "shap_summary_tuned_random_forest.png",
        bbox_inches="tight",
        dpi=300
    )
    plt.close()

    print("Calculating mean absolute SHAP values...")
    shap_importance = pd.DataFrame({
        "feature": X_sample.columns,
        "mean_abs_shap": np.abs(shap_values_class_1).mean(axis=0)
    }).sort_values(by="mean_abs_shap", ascending=False)

    shap_importance.to_csv(
        REPORTS_DIR / "shap_feature_importance.csv",
        index=False
    )

    print("Saving SHAP feature importance bar chart...")
    top_features = shap_importance.head(10)

    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=top_features,
        x="mean_abs_shap",
        y="feature"
    )
    plt.title("Top 10 SHAP Feature Importances - Tuned Random Forest")
    plt.xlabel("Mean Absolute SHAP Value")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(
        IMAGES_DIR / "shap_feature_importance_bar.png",
        bbox_inches="tight",
        dpi=300
    )
    plt.close()

    print("\nTop 10 SHAP Features:")
    print(top_features.round(4))

    print("\nSHAP analysis complete.")


if __name__ == "__main__":
    main()