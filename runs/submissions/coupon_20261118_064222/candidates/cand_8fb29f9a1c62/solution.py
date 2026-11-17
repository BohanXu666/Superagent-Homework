import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from superagent.contracts import PredictionOutput


def _as_dataframe(X):
    if isinstance(X, pd.DataFrame):
        return X.copy()
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return pd.DataFrame(arr)


def _apply_ordinal_mappings(X):
    X = X.copy()
    freq_map = {'never': 0, 'less1': 1, '1~3': 2, '4~8': 3, 'gt8': 4}
    mappings = {
        1: {'7AM': 0, '10AM': 1, '2PM': 2, '6PM': 3, '10PM': 4},
        3: {'2h': 0, '1d': 1},
        8: {
            'Some High School': 0,
            'High School Graduate': 1,
            'Some college - no degree': 2,
            'Associates degree': 3,
            'Bachelors degree': 4,
            'Graduate degree (Masters, Doctorate)': 5,
        },
        10: {
            'Less than $12500': 0,
            '$12500 - $24999': 1,
            '$25000 - $37499': 2,
            '$37500 - $49999': 3,
            '$50000 - $62499': 4,
            '$62500 - $74999': 5,
            '$75000 - $87499': 6,
            '$87500 - $99999': 7,
            '$100000 or More': 8,
        },
        11: freq_map,
        12: freq_map,
        13: freq_map,
        14: freq_map,
        15: freq_map,
    }
    for idx, mapping in mappings.items():
        if idx >= X.shape[1]:
            continue
        col = X.iloc[:, idx]

        def _map_val(v):
            if pd.isna(v):
                return np.nan
            s = str(v).strip()
            return mapping.get(s, np.nan)

        mapped = col.map(_map_val)
        if mapped.notna().mean() >= 0.5:
            X.iloc[:, idx] = mapped
    return X


def fit_predict(train_features, train_labels, predict_features, task_spec):
    X_train = _as_dataframe(train_features)
    X_pred = _as_dataframe(predict_features)

    if isinstance(predict_features, pd.DataFrame):
        X_pred = X_pred.reindex(columns=X_train.columns)
    else:
        X_pred.columns = X_train.columns[:X_pred.shape[1]]

    X_train = _apply_ordinal_mappings(X_train)
    X_pred = _apply_ordinal_mappings(X_pred)

    y = np.asarray(train_labels).ravel()

    numeric_cols = []
    categorical_cols = []
    for col in X_train.columns:
        s = X_train[col]
        if pd.api.types.is_numeric_dtype(s):
            numeric_cols.append(col)
            continue
        converted = pd.to_numeric(s, errors='coerce')
        if converted.notna().mean() >= 0.95:
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    for col in numeric_cols:
        X_train[col] = pd.to_numeric(X_train[col], errors='coerce')
        X_pred[col] = pd.to_numeric(X_pred[col], errors='coerce')

    for col in categorical_cols:
        X_train[col] = X_train[col].astype(object).where(X_train[col].notna(), 'missing').astype(str)
        X_pred[col] = X_pred[col].astype(object).where(X_pred[col].notna(), 'missing').astype(str)

    transformers = []
    if numeric_cols:
        transformers.append(('num', SimpleImputer(strategy='median'), numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan))
        ])
        transformers.append(('cat', cat_pipe, categorical_cols))

    preprocessor = ColumnTransformer(transformers, remainder='drop')

    cat_mask = [False] * len(numeric_cols) + [True] * len(categorical_cols)
    if not categorical_cols:
        cat_mask = None

    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        categorical_features=cat_mask
    )

    pipe = Pipeline([('preprocessor', preprocessor), ('model', model)])
    pipe.fit(X_train, y)

    proba = pipe.predict_proba(X_pred)
    model_classes = list(pipe.named_steps['model'].classes_)

    if isinstance(task_spec, dict):
        class_labels = task_spec.get('class_labels', [0, 1])
    else:
        class_labels = getattr(task_spec, 'class_labels', [0, 1])

    probabilities = np.zeros((len(X_pred), len(class_labels)), dtype=float)
    for j, label in enumerate(class_labels):
        if label in model_classes:
            probabilities[:, j] = proba[:, model_classes.index(label)]

    row_sums = probabilities.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    probabilities = probabilities / row_sums

    labels = np.asarray(class_labels)[np.argmax(probabilities, axis=1)]
    return PredictionOutput(labels=labels, probabilities=probabilities)