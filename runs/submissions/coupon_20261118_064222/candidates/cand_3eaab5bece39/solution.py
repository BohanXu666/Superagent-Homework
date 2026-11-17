import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from superagent.contracts import PredictionOutput


def _as_frame(X):
    if isinstance(X, pd.DataFrame):
        arr = X.to_numpy(dtype=object)
    else:
        arr = np.asarray(X, dtype=object)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return pd.DataFrame(arr)


def _to_numeric_frame(X):
    return X.apply(pd.to_numeric, errors='coerce')


def _make_onehot():
    try:
        return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown='ignore', sparse=False)


def fit_predict(train_features, train_labels, predict_features, task_spec):
    X_train = _as_frame(train_features)
    X_pred = _as_frame(predict_features)
    n_features = X_train.shape[1]

    numeric_cols = [c for c in [0, 5, 7, 16, 17, 18, 19, 20] if c < n_features]
    cat_cols = [c for c in range(n_features) if c not in numeric_cols]

    numeric_transformer = Pipeline(steps=[
        ('to_numeric', FunctionTransformer(_to_numeric_frame, validate=False)),
        ('imputer', SimpleImputer(strategy='median'))
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='__MISSING__')),
        ('onehot', _make_onehot())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, cat_cols)
        ],
        remainder='drop',
        sparse_threshold=0.0
    )

    model = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=42
    )

    clf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    y_train = np.asarray(train_labels).ravel()
    clf.fit(X_train, y_train)

    labels = clf.predict(X_pred)
    class_labels = list(task_spec.get('class_labels', [0, 1]))

    proba = None
    if hasattr(clf, 'predict_proba'):
        raw = clf.predict_proba(X_pred)
        model_classes = list(clf.named_steps['model'].classes_)
        proba = np.zeros((raw.shape[0], len(class_labels)), dtype=float)
        for j, c in enumerate(class_labels):
            if c in model_classes:
                proba[:, j] = raw[:, model_classes.index(c)]

    return PredictionOutput(labels=labels, probabilities=proba)