import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
try:
    from .feature_preprocessing import clean_categorical_codes
except ImportError:
    from feature_preprocessing import clean_categorical_codes

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "credit_default_cleaned.csv"

TARGET_COLUMN = "default_next_month"
TEST_SIZE = 0.20
RANDOM_STATE = 42


def load_data(file_path: Path = DATA_PATH) -> pd.DataFrame:
    """
    Load the processed credit-default dataset
    and normalize categorical codes.
    """

    df = pd.read_csv(file_path)

    df = clean_categorical_codes(df)

    return df


def split_features_target(df: pd.DataFrame):
    """Separate model features from the target variable."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    return X, y


def create_train_test_split(df: pd.DataFrame):
    """
    Create the project's permanent stratified train/test split.

    The test set is reserved for final model evaluation only.
    Hyperparameter tuning, cross-validation, and threshold selection
    must use the training data only.
    """
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def print_split_summary(y_train, y_test):
    """Print class counts and proportions for verification."""
    print("\nTraining set")
    print("------------")
    print(f"Rows: {len(y_train):,}")
    print(y_train.value_counts().sort_index())
    print("\nClass proportions:")
    print(y_train.value_counts(normalize=True).sort_index().round(4))

    print("\nFinal test set")
    print("--------------")
    print(f"Rows: {len(y_test):,}")
    print(y_test.value_counts().sort_index())
    print("\nClass proportions:")
    print(y_test.value_counts(normalize=True).sort_index().round(4))


def main():
    print("Loading processed dataset...")
    df = load_data()

    print("Creating permanent stratified train/test split...")
    X_train, X_test, y_train, y_test = create_train_test_split(df)

    print_split_summary(y_train, y_test)

    print("\nFeature counts:")
    print(f"Training features: {X_train.shape}")
    print(f"Testing features:  {X_test.shape}")

    print(
        "\nIMPORTANT: The final test set must not be used for "
        "hyperparameter tuning or threshold selection."
    )


if __name__ == "__main__":
    main()