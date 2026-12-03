# Week 11: Applied Machine Learning — Exercises

Last week you trained models. This week you build them the way they are built in practice: one clean pipeline that preprocesses and models in a single object, tuned systematically, saved to disk, and reused for new data.

**Starter file:** `pipeline.py` — five helper functions with docstrings. Fill in each function body so the tests pass, then use them in the project tasks below.

**How to run the tests**

```bash
pip install -r requirements.txt
pytest -q
```

---

## Part A — Complete the helpers in `pipeline.py`

1. **`build_pipeline(numeric_features, categorical_features, model)`** — return a scikit-learn `Pipeline` whose first step is a `ColumnTransformer`:
   - numeric columns: median imputation, then `StandardScaler`
   - categorical columns: most-frequent imputation, then `OneHotEncoder(handle_unknown="ignore")`
   - final step: the given `model`.
2. **`tune_random_forest(X, y)`** — run a small `GridSearchCV` over a random forest (search a few values of `n_estimators`, `max_depth`, and `min_samples_leaf`) and return `(best_params, best_score)`.
3. **`save_model(model, path)` / `load_model(path)`** — save and load a fitted model with `joblib`.
4. **`predict_from_csv(model, csv_path)`** — read a CSV of new rows with pandas and return the model's predictions as a NumPy array.

## Part B — Project tasks

1. **Rebuild the Titanic model as a full pipeline.** Take your Week 10 Titanic work and rebuild it with `build_pipeline`: numeric features (age, fare, …) and categorical features (sex, class, embarked, …) preprocessed inside the pipeline — no manual encoding before the split. Train it, and report accuracy and F1 on a held-out test set. Compare with your Week 10 result.
2. **Tune a random forest and report the gain.** On the same data, fit a default `RandomForestClassifier` inside a pipeline, then run `tune_random_forest`. Report the default score, the tuned score, the best parameters, and the gain (tuned − default). Look at the tuned model's feature importances (or permutation importance) — which features matter most, and does that make sense?
3. **Predict on new rows from a CSV.** Save your best model with `save_model`. Create a small CSV with a handful of new passenger rows (same columns as your training features, no label column). Load the model back with `load_model` and use `predict_from_csv` to produce predictions. Print each row with its prediction.

## Deliverable — Mini-project 2

An **end-to-end ML pipeline with a saved model**: a notebook (or script) that loads raw data, builds one pipeline, tunes it, evaluates it on held-out data, saves the final model to disk, and loads it again to predict on new rows. Include a short written summary: the final score, the best parameters, and the top features.

## Submitting

1. Push your completed repo to GitHub — the Actions workflow runs the tests on every push.
2. Paste the link to your repository as your submission in Google Classroom.
