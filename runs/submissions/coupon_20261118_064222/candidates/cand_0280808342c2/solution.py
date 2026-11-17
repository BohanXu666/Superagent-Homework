import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from superagent.contracts import PredictionOutput


def _to_frame(X):
    if isinstance(X, pd.DataFrame):
        df = X.reset_index(drop=True).copy()
    elif isinstance(X, dict):
        df = pd.DataFrame(X)
    else:
        arr = np.asarray(X)
        if getattr(arr.dtype, 'names', None):
            df = pd.DataFrame({n: arr[n] for n in arr.dtype.names})
        else:
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            df = pd.DataFrame(arr)
    # Force positional integer column labels so integer indexing is always valid.
    df.columns = list(range(df.shape[1]))
    return df


def fit_predict(train_features, train_labels, predict_features, task_spec):
    X_train = _to_frame(train_features)
    X_pred = _to_frame(predict_features)

    n_cols = X_train.shape[1]
    if X_pred.shape[1] != n_cols:
        X_pred = X_pred.iloc[:, :n_cols]
        while X_pred.shape[1] < n_cols:
            X_pred[X_pred.shape[1]] = np.nan

    y = np.asarray(train_labels).ravel()

    numeric_cols = [c for c in [0, 5, 7, 16, 17, 18, 19, 20] if c < n_cols]
    cat_cols = [c for c in range(n_cols) if c not in numeric_cols]

    for c in numeric_cols:
        X_train[c] = pd.to_numeric(X_train[c], errors='coerce')
        X_pred[c] = pd.to_numeric(X_pred[c], errors='coerce')

    for c in cat_cols:
        X_train[c] = X_train[c].astype(object).where(X_train[c].notna(), np.nan)
        X_pred[c] = X_pred[c].astype(object).where(X_pred[c].notna(), np.nan)
        X_train[c] = X_train[c].apply(lambda v: str(v) if pd.notna(v) else np.nan)
        X_pred[c] = X_pred[c].apply(lambda v: str(v) if pd.notna(v) else np.nan)

    numeric_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median'))
    ])
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_pipe, numeric_cols),
        ('cat', cat_pipe, cat_cols)
    ], remainder='drop')

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        max_features='sqrt',
        n_jobs=-1,
        random_state=42
    )

    pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    pipe.fit(X_train, y)

    preds = pipe.predict(X_pred)
    proba = pipe.predict_proba(X_pred)

    if isinstance(task_spec, dict):
        class_labels = list(task_spec.get('class_labels', [0, 1]))
    else:
        class_labels = list(getattr(task_spec, 'class_labels', [0, 1]))

    model_classes = list(pipe.named_steps['model'].classes_)
    aligned = np.zeros((len(preds), len(class_labels)), dtype=float)
    for j, cl in enumerate(class_labels):
        if cl in model_classes:
            aligned[:, j] = proba[:, model_classes.index(cl)]

    row_sums = aligned.sum(axis=1, keepdims=True)
    aligned = np.divide(
        aligned,
        row_sums,
        out=np.full_like(aligned, 1.0 / len(class_labels)),
        where=row_sums > 0
    )

    return PredictionOutput(labels=preds, probabilities=aligned)
