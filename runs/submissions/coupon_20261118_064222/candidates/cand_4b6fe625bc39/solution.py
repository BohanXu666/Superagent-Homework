import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold
from superagent.contracts import PredictionOutput


def _as_dataframe(X):
    if isinstance(X, pd.DataFrame):
        return X.copy()
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return pd.DataFrame(arr)


def _target_encode_column(train_series, y, pred_series, n_splits=5, smoothing=20.0, random_state=42):
    y = np.asarray(y).ravel()
    global_mean = float(np.mean(y))
    train_te = np.full(len(train_series), global_mean, dtype=float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for tr_idx, va_idx in kf.split(train_series):
        tr_s = train_series.iloc[tr_idx]
        tr_y = y[tr_idx]
        df = pd.DataFrame({'cat': tr_s.values, 'y': tr_y})
        agg = df.groupby('cat')['y'].agg(['mean', 'count'])
        fold_global = float(np.mean(tr_y))
        smoothed = (agg['mean'] * agg['count'] + fold_global * smoothing) / (agg['count'] + smoothing)
        mapping = smoothed.to_dict()
        va_cats = train_series.iloc[va_idx].values
        train_te[va_idx] = [mapping.get(c, fold_global) for c in va_cats]
    df_full = pd.DataFrame({'cat': train_series.values, 'y': y})
    agg_full = df_full.groupby('cat')['y'].agg(['mean', 'count'])
    smoothed_full = (agg_full['mean'] * agg_full['count'] + global_mean * smoothing) / (agg_full['count'] + smoothing)
    mapping_full = smoothed_full.to_dict()
    pred_te = np.array([mapping_full.get(c, global_mean) for c in pred_series.values], dtype=float)
    return train_te, pred_te


def fit_predict(train_features, train_labels, predict_features, task_spec):
    X_train = _as_dataframe(train_features)
    X_pred = _as_dataframe(predict_features)

    if isinstance(predict_features, pd.DataFrame):
        X_pred = X_pred.reindex(columns=X_train.columns)
    else:
        X_pred.columns = X_train.columns[:X_pred.shape[1]]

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

    te_cols = []
    for col in categorical_cols:
        te_name = f'{col}__target_enc'
        tr_te, pr_te = _target_encode_column(X_train[col], y, X_pred[col])
        X_train[te_name] = tr_te
        X_pred[te_name] = pr_te
        te_cols.append(te_name)

    numeric_cols = numeric_cols + te_cols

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