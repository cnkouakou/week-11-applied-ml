"""Week 11: Applied Machine Learning — starter helpers.

Fill in each function body so the tests in tests/test_pipeline.py pass.
Do not change the function names or signatures.
"""

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_pipeline(numeric_features, categorical_features, model):
    """Build a preprocessing + model pipeline.

    Numeric features: median imputation, then StandardScaler.
    Categorical features: most-frequent imputation, then
    OneHotEncoder(handle_unknown="ignore").

    Returns:
        A fitted-ready sklearn Pipeline with steps "preprocess" and "model".
    """
    raise NotImplementedError("TODO: build a ColumnTransformer and Pipeline")


def tune_random_forest(X, y):
    """Tune a RandomForestClassifier with a small GridSearchCV grid.

    Returns:
        (best_params, best_score): the best hyperparameters found (dict)
        and the best cross-validation score (float).
    """
    raise NotImplementedError("TODO: run GridSearchCV over a small grid")


def save_model(model, path):
    """Save a fitted model to disk with joblib."""
    raise NotImplementedError("TODO: joblib.dump")


def load_model(path):
    """Load a model previously saved with save_model."""
    raise NotImplementedError("TODO: joblib.load")


def predict_from_csv(model, csv_path):
    """Read new rows from a CSV file and return the model's predictions.

    Returns:
        A NumPy array of predictions, one per CSV row.
    """
    raise NotImplementedError("TODO: read the CSV with pandas and predict")
