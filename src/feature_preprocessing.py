from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CATEGORICAL_FEATURES = [
    "sex",
    "education",
    "marriage"
]


def clean_categorical_codes(df):
    """
    Consolidate rare/undocumented categorical codes.

    Education:
        1 = graduate school
        2 = university
        3 = high school
        4 = other
        0, 5, 6 -> other

    Marriage:
        1 = married
        2 = single
        3 = other
        0 -> other
    """

    df = df.copy()

    df["education"] = df["education"].replace({
        0: 4,
        5: 4,
        6: 4
    })

    df["marriage"] = df["marriage"].replace({
        0: 3
    })

    return df


def build_tree_preprocessor(X):
    """
    Preprocessing for tree-based models.

    Nominal categorical variables are one-hot encoded.
    Numeric variables, including PAY status variables,
    are passed through unchanged.
    """

    numeric_features = [
        col for col in X.columns
        if col not in CATEGORICAL_FEATURES
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_FEATURES
            ),
            (
                "numeric",
                "passthrough",
                numeric_features
            )
        ]
    )

    return preprocessor


def build_logistic_preprocessor(X):
    """
    Preprocessing for Logistic Regression.

    Categorical features are one-hot encoded.
    Numeric features are standardized.
    """

    numeric_features = [
        col for col in X.columns
        if col not in CATEGORICAL_FEATURES
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_FEATURES
            ),
            (
                "numeric",
                StandardScaler(),
                numeric_features
            )
        ]
    )

    return preprocessor