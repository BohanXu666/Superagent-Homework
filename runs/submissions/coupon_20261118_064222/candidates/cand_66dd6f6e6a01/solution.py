import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from superagent.contracts import PredictionOutput


def _to_frame(X, columns=None):
    if isinstance(X, pd.DataFrame):
        df = X.copy()
        if columns is not None:
            df = df.reindex(columns=columns)
        return df
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if columns is None:
        columns = [f"feature_{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=columns)


def fit_predict(train_features, train_labels, predict_features, task_spec):
    if isinstance(train_features, pd.DataFrame):
        cols = list(train_features.columns)
    else:
        arr = np.asarray(train_features)
        cols = [f"feature_{i}" for i in range(arr.shape[1])]

    X_train = _to_frame(train_features, cols)
    X_pred = _to_frame(predict_features, cols)

    numeric_idx = {0, 5, 7, 16, 17, 18, 19, 20}
    numeric_cols = [c for i, c in enumerate(cols) if i in numeric_idx]
    cat_cols = [c for i, c in enumerate(cols) if i not in numeric_idx]

    for c in numeric_cols:
        X_train[c] = pd.to_numeric(X_train[c], errors="coerce")
        X_pred[c] = pd.to_numeric(X_pred[c], errors="coerce")

    for c in cat_cols:
        X_train[c] = X_train[c].astype(object).where(X_train[c].notna(), "__MISSING__").astype(str)
        X_pred[c] = X_pred[c].astype(object).where(X_pred[c].notna(), "__MISSING__").astype(str)

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    ])

    pre = ColumnTransformer([
        ("num", num_pipe, numeric_cols),
        ("cat", cat_pipe, cat_cols)
    ], remainder="drop")

    clf = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.06,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42
    )

    model = Pipeline([
        ("pre", pre),
        ("clf", clf)
    ])

    y = np.asarray(train_labels).ravel()
    model.fit(X_train, y)

    pred = model.predict(X_pred)
    proba = model.predict_proba(X_pred)
    classes = list(model.named_steps["clf"].classes_)

    if isinstance(task_spec, dict):
        class_labels = list(task_spec.get("class_labels", [0, 1]))
    else:
        class_labels = list(getattr(task_spec, "class_labels", [0, 1]))

    proba_out = np.zeros((len(pred), len(class_labels)), dtype=float)
    for j, lab in enumerate(class_labels):
        if lab in classes:
            proba_out[:, j] = proba[:, classes.index(lab)]

    return PredictionOutput(labels=np.asarray(pred), probabilities=proba_out)
