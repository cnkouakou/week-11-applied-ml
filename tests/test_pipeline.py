"""Tests for Week 11 helpers in pipeline.py."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from pipeline import (
    build_pipeline,
    load_model,
    predict_from_csv,
    save_model,
    tune_random_forest,
)


def make_tiny_frame():
    """A tiny mixed-type dataset: 2 numeric + 1 categorical feature."""
    rng = np.random.RandomState(42)
    n = 60
    df = pd.DataFrame(
        {
            "age": rng.randint(18, 70, size=n).astype(float),
            "fare": rng.normal(50.0, 20.0, size=n).round(2),
            "sex": rng.choice(["female", "male"], size=n),
        }
    )
    # Label depends mostly on age so a model can learn something.
    df["survived"] = (df["age"] + rng.normal(0, 8, size=n) > 40).astype(int)
    # Sprinkle in a couple of missing values the imputers must handle.
    df.loc[0, "age"] = np.nan
    df.loc[1, "sex"] = None
    return df


def test_build_pipeline_fits_and_predicts():
    df = make_tiny_frame()
    X = df[["age", "fare", "sex"]]
    y = df["survived"]
    pipe = build_pipeline(["age", "fare"], ["sex"], LogisticRegression(max_iter=1000))
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert len(preds) == len(df)
    assert set(np.unique(preds)) <= {0, 1}
    score = pipe.score(X, y)
    assert 0.0 <= score <= 1.0


def test_tune_random_forest_returns_grid_params_and_valid_score():
    df = make_tiny_frame()
    X = pd.get_dummies(df[["age", "fare", "sex"]], columns=["sex"]).fillna(0)
    y = df["survived"]
    best_params, best_score = tune_random_forest(X, y)
    assert isinstance(best_params, dict)
    assert "n_estimators" in best_params
    assert "max_depth" in best_params
    assert 0.0 <= best_score <= 1.0


def test_save_and_load_model_round_trip(tmp_path):
    df = make_tiny_frame()
    X = df[["age", "fare", "sex"]]
    y = df["survived"]
    pipe = build_pipeline(
        ["age", "fare"], ["sex"], RandomForestClassifier(n_estimators=10, random_state=42)
    )
    pipe.fit(X, y)
    path = tmp_path / "model.joblib"
    save_model(pipe, path)
    assert path.exists()
    loaded = load_model(path)
    assert np.array_equal(pipe.predict(X), loaded.predict(X))


def test_predict_from_csv(tmp_path):
    df = make_tiny_frame()
    X = df[["age", "fare", "sex"]]
    y = df["survived"]
    pipe = build_pipeline(["age", "fare"], ["sex"], LogisticRegression(max_iter=1000))
    pipe.fit(X, y)
    new_rows = pd.DataFrame(
        {
            "age": [25.0, 60.0, 45.0],
            "fare": [30.0, 80.0, 55.0],
            "sex": ["female", "male", "female"],
        }
    )
    csv_path = tmp_path / "new_rows.csv"
    new_rows.to_csv(csv_path, index=False)
    preds = predict_from_csv(pipe, csv_path)
    assert isinstance(preds, np.ndarray)
    assert len(preds) == 3
    assert np.array_equal(preds, pipe.predict(new_rows))
