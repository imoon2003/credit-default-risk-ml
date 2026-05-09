import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


DATA_PATH = Path("data/processed/credit_default_cleaned.csv")
MODELS_DIR = Path("models")


def load_data(file_path: Path) -> pd.DataFrame:
    """Load cleaned credit default dataset."""
    return pd.read_csv(file_path)


def split_data(df: pd.DataFrame):
    """Split dataset into training and testing sets using stratified sampling."""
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


def train_logistic_regression(X_train, y_train):
    """
    Train Logistic Regression baseline model.
    Scaling is included because Logistic Regression is sensitive to feature scale.
    """
    logistic_model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42))
        ]
    )

    logistic_model.fit(X_train, y_train)
    return logistic_model


def train_random_forest(X_train, y_train):
    """
    Train Random Forest model.
    Random Forest can capture non-linear relationships and does not require scaling.
    """
    random_forest_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    random_forest_model.fit(X_train, y_train)
    return random_forest_model


def save_model(model, file_path: Path) -> None:
    """Save trained model to the models folder."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, file_path)
    print(f"Saved model to: {file_path}")


def main():
    print("Loading processed dataset...")
    df = load_data(DATA_PATH)

    print("Splitting data...")
    X_train, X_test, y_train, y_test = split_data(df)

    print("Training Logistic Regression model...")
    logistic_model = train_logistic_regression(X_train, y_train)

    print("Training Random Forest model...")
    random_forest_model = train_random_forest(X_train, y_train)

    print("Saving trained models...")
    save_model(logistic_model, MODELS_DIR / "logistic_regression_model.pkl")
    save_model(random_forest_model, MODELS_DIR / "random_forest_model.pkl")

    print("Training complete.")
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")


if __name__ == "__main__":
    main()