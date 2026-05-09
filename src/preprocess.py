import pandas as pd
from pathlib import Path


RAW_DATA_PATH = Path("data/raw/default_of_credit_card_clients.csv")
PROCESSED_DATA_PATH = Path("data/processed/credit_default_cleaned.csv")


def load_data(file_path: Path) -> pd.DataFrame:
    """
    Load the raw credit default dataset.
    The UCI dataset often has an extra header row, so skiprows=1 is used.
    """
    df = pd.read_csv(file_path, skiprows=1)
    return df


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and standardize column names.
    """
    df = df.copy()

    df.columns = (
        df.columns
        .str.strip()
        .str.replace(" ", "_")
        .str.replace(".", "_", regex=False)
        .str.lower()
    )

    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the dataset by removing unnecessary columns,
    renaming the target variable, and checking for missing values.
    """
    df = df.copy()

    # Remove ID column if it exists
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # Rename target column for readability
    target_column_options = [
        "default_payment_next_month",
        "default_payment_next_month_",
        "default_payment_next_month"
    ]

    for col in df.columns:
        if "default" in col and "next" in col and "month" in col:
            df = df.rename(columns={col: "default_next_month"})
            break

    # Check for missing values
    missing_values = df.isnull().sum().sum()
    print(f"Missing values in dataset: {missing_values}")

    # Check duplicate rows after removing ID column
    # Reasoning: These may represent different customers with identical feature values,
    # so report them but do not remove them automatically.
    duplicate_rows = df.duplicated().sum()
    print(f"Duplicate rows found after removing ID column: {duplicate_rows}")

    return df


def save_processed_data(df: pd.DataFrame, file_path: Path) -> None:
    """
    Save cleaned dataset to the processed data folder.
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(file_path, index=False)
    print(f"Processed data saved to: {file_path}")
    print(f"Final dataset shape: {df.shape}")


def main():
    print("Loading raw dataset...")
    df = load_data(RAW_DATA_PATH)

    print("Cleaning column names...")
    df = clean_column_names(df)

    print("Preprocessing dataset...")
    cleaned_df = preprocess_data(df)

    print("Saving processed dataset...")
    save_processed_data(cleaned_df, PROCESSED_DATA_PATH)


if __name__ == "__main__":
    main()