import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, LabelEncoder


TARGET_COLUMN = "performance_label"
DROP_COLUMNS = ["employee_id", "performance_score"]  # Avoid leakage from final score.


def load_data(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)


def split_features_target(df: pd.DataFrame):
    X = df.drop(columns=[TARGET_COLUMN] + DROP_COLUMNS)
    y = df[TARGET_COLUMN]
    return X, y


def build_preprocessor(X: pd.DataFrame):
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor, numeric_features, categorical_features


def prepare_train_test_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    X, y = split_features_target(df)
    preprocessor, numeric_features, categorical_features = build_preprocessor(X)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        random_state=random_state,
        stratify=y_encoded,
    )

    metadata = {
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "label_encoder": label_encoder,
    }
    return X_train, X_test, y_train, y_test, preprocessor, metadata


def save_label_encoder(label_encoder, path: str = "models/label_encoder.pkl"):
    joblib.dump(label_encoder, path)

