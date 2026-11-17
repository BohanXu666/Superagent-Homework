import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from superagent.contracts import PredictionOutput


def _as_frame(X):
    if isinstance(X, pd.DataFrame):
        df = X.copy()
    else:
        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        df = pd.DataFrame(arr)
    for c in list(df.columns):
        s = df[c]
        s = s.where(pd.notna(s), '__MISSING__')
        df[c] = s.astype(str)
    return df


def fit_predict(train_features, train_labels, predict_features, task_spec):
    X_train = _as_frame(train_features)
    X_pred = _as_frame(predict_features)
    y_train = np.asarray(train_labels).ravel()
    cols = list(X_train.columns)
    X_pred = X_pred.reindex(columns=cols, fill_value='__MISSING__')

    pre = ColumnTransformer(
        transformers=[
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore'))
            ]), cols)
        ],
        remainder='drop'
    )
    clf = RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=4,
        max_features='sqrt',
        n_jobs=-1,
        random_state=42
    )
    model = Pipeline([('pre', pre), ('clf', clf)])
    model.fit(X_train, y_train)

    labels = model.predict(X_pred)
    proba = model.predict_proba(X_pred)
    classes = model.named_steps['clf'].classes_
    if isinstance(task_spec, dict):
        class_labels = list(task_spec.get('class_labels', [0, 1]))
    else:
        class_labels = [0, 1]

    out_proba = np.zeros((len(labels), len(class_labels)), dtype=float)
    for j, c in enumerate(class_labels):
        idx = np.where(classes == c)[0]
        if len(idx):
            out_proba[:, j] = proba[:, idx[0]]

    return PredictionOutput(labels=labels, probabilities=out_proba)