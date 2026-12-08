import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    f1_score,
)

# ---- Speed settings ----
MAX_TRAIN_ROWS = 20000       # larger datasets are sampled down for training
MAX_CATEGORIES = 50          # text columns with more unique values are skipped
ID_LIKE_RATIO = 0.9          # text columns that are ~unique per row are skipped
N_TREES = 60
MAX_DEPTH = 14


def detect_problem_type(target):
    """Detect regression or classification."""
    if pd.api.types.is_numeric_dtype(target):
        if target.nunique() > 15:
            return "Regression"
    return "Classification"


def train_prediction_models(df, target_column):
    """Train and compare multiple ML models (fast version)."""

    data = df.copy()

    # Remove rows where target is missing, and duplicates
    data = data.dropna(subset=[target_column])
    data = data.drop_duplicates()

    # Sample very large datasets
    if len(data) > MAX_TRAIN_ROWS:
        data = data.sample(MAX_TRAIN_ROWS, random_state=42)

    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Remove unusable columns
    X = X.dropna(axis=1, how="all")

    datetime_columns = X.select_dtypes(include=["datetime", "datetimetz"]).columns
    X = X.drop(columns=datetime_columns)

    # Drop ID-like / very high-cardinality text columns (slow and useless)
    dropped = []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]):
            continue
        n_unique = X[c].nunique(dropna=True)
        if n_unique > MAX_CATEGORIES or n_unique > ID_LIKE_RATIO * len(X):
            dropped.append(c)
    X = X.drop(columns=dropped)

    if X.shape[1] == 0:
        raise ValueError("No usable feature columns found.")

    if len(X) < 10:
        raise ValueError("At least 10 usable rows are required.")

    problem_type = detect_problem_type(y)

    if problem_type == "Classification" and y.nunique() < 2:
        raise ValueError("Classification needs at least 2 target classes.")

    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers)

    # Classification target encoding
    label_encoder = None
    if problem_type == "Classification":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y.astype(str))

    # Split data
    stratify_value = None
    if problem_type == "Classification":
        counts = pd.Series(y).value_counts()
        if counts.min() >= 2 and len(y) >= 10:
            stratify_value = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_value
    )

    # Preprocess ONCE (not once per model)
    Xt_train = preprocessor.fit_transform(X_train)
    Xt_test = preprocessor.transform(X_test)

    # Models to compare (multi-core, limited depth)
    if problem_type == "Regression":
        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(max_depth=MAX_DEPTH, random_state=42),
            "Random Forest": RandomForestRegressor(
                n_estimators=N_TREES, max_depth=MAX_DEPTH, n_jobs=-1, random_state=42
            ),
        }
    else:
        models = {
            "Logistic Regression": LogisticRegression(max_iter=300),
            "Decision Tree": DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=42),
            "Random Forest": RandomForestClassifier(
                n_estimators=N_TREES, max_depth=MAX_DEPTH, n_jobs=-1, random_state=42
            ),
        }

    results = []
    trained_models = {}

    for model_name, algorithm in models.items():
        algorithm.fit(Xt_train, y_train)
        predictions = algorithm.predict(Xt_test)

        if problem_type == "Regression":
            mae = mean_absolute_error(y_test, predictions)
            rmse = np.sqrt(mean_squared_error(y_test, predictions))
            r2 = r2_score(y_test, predictions)
            results.append({
                "Model": model_name,
                "R2 Score": round(r2, 4),
                "MAE": round(mae, 4),
                "RMSE": round(rmse, 4),
            })
        else:
            accuracy = accuracy_score(y_test, predictions)
            f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)
            results.append({
                "Model": model_name,
                "Accuracy": round(accuracy, 4),
                "F1 Score": round(f1, 4),
            })

        # Fitted preprocessor + fitted model = ready-to-use pipeline
        trained_models[model_name] = Pipeline([
            ("preprocessor", preprocessor),
            ("model", algorithm),
        ])

    results_df = pd.DataFrame(results)

    sort_col = "R2 Score" if problem_type == "Regression" else "Accuracy"
    best_model_name = results_df.sort_values(sort_col, ascending=False).iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    return {
        "problem_type": problem_type,
        "target_column": target_column,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "results": results_df,
        "features": X.columns.tolist(),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "dropped_columns": dropped,
        "label_encoder": label_encoder,
        "test_size": len(X_test),
        "trained_rows": len(X_train) + len(X_test),
    }


def predict_new_record(model_result, input_data):
    """Predict using the selected best model."""
    model = model_result["best_model"]

    input_df = pd.DataFrame([input_data], columns=model_result["features"])

    prediction = model.predict(input_df)[0]

    if model_result["problem_type"] == "Classification":
        prediction = model_result["label_encoder"].inverse_transform(
            [int(prediction)]
        )[0]

    return prediction