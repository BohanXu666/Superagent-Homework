import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from superagent.contracts import PredictionOutput


def _to_2d(a):
    if hasattr(a, 'values'):
        a = a.values
    arr = np.asarray(a)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def _is_missing(v):
    if v is None:
        return True
    try:
        if np.isscalar(v) and np.isnan(v):
            return True
    except Exception:
        pass
    s = str(v).strip()
    return s == '' or s.lower() in ('nan', 'none', 'null', 'na')


def _to_float(v):
    if _is_missing(v):
        return np.nan
    try:
        return float(v)
    except Exception:
        return np.nan


def fit_predict(train_features, train_labels, predict_features, task_spec):
    X_train = _to_2d(train_features)
    X_pred = _to_2d(predict_features)
    y = np.asarray(train_labels).ravel()

    n_train, n_features = X_train.shape
    n_pred = X_pred.shape[0]

    numeric_cols = []
    categorical_cols = []

    for j in range(n_features):
        col = X_train[:, j]
        numeric_ok = True
        for v in col:
            if _is_missing(v):
                continue
            try:
                float(v)
            except Exception:
                numeric_ok = False
                break
        if numeric_ok:
            numeric_cols.append(j)
        else:
            categorical_cols.append(j)

    Xtr = np.empty((n_train, n_features), dtype=float)
    Xte = np.empty((n_pred, n_features), dtype=float)

    for j in numeric_cols:
        tr_col = np.array([_to_float(v) for v in X_train[:, j]], dtype=float)
        te_col = np.array([_to_float(v) for v in X_pred[:, j]], dtype=float)
        if np.all(np.isnan(tr_col)):
            fill = 0.0
        else:
            fill = float(np.nanmedian(tr_col))
        Xtr[:, j] = np.where(np.isnan(tr_col), fill, tr_col)
        Xte[:, j] = np.where(np.isnan(te_col), fill, te_col)

    for j in categorical_cols:
        tr_col = np.array([('__MISSING__' if _is_missing(v) else str(v)) for v in X_train[:, j]], dtype=object)
        te_col = np.array([('__MISSING__' if _is_missing(v) else str(v)) for v in X_pred[:, j]], dtype=object)
        categories = sorted(set(tr_col.tolist()))
        mapping = {c: i for i, c in enumerate(categories)}
        Xtr[:, j] = np.array([mapping.get(v, -1) for v in tr_col], dtype=float)
        Xte[:, j] = np.array([mapping.get(v, -1) for v in te_col], dtype=float)

    class_labels = task_spec.get('class_labels', [0, 1]) if isinstance(task_spec, dict) else getattr(task_spec, 'class_labels', [0, 1])

    unique_y = np.unique(y)
    if len(unique_y) < 2:
        only = unique_y[0]
        labels = np.full(n_pred, only)
        probs = np.zeros((n_pred, len(class_labels)), dtype=float)
        for i, c in enumerate(class_labels):
            if c == only:
                probs[:, i] = 1.0
        return PredictionOutput(labels=labels, probabilities=probs)

    model = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42,
    )
    model.fit(Xtr, y)

    labels = model.predict(Xte)
    raw_proba = model.predict_proba(Xte)
    model_classes = list(model.classes_)

    probs = np.zeros((n_pred, len(class_labels)), dtype=float)
    for i, c in enumerate(class_labels):
        if c in model_classes:
            probs[:, i] = raw_proba[:, model_classes.index(c)]

    return PredictionOutput(labels=labels, probabilities=probs)