import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from superagent.contracts import PredictionOutput

def _clean_value(v):
    if v is None:
        return 'MISSING'
    try:
        if np.isnan(v):
            return 'MISSING'
    except (TypeError, ValueError):
        pass
    return str(v)

def _stringify(X):
    X = np.asarray(X, dtype=object)
    out = np.empty(X.shape, dtype=object)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            out[i, j] = _clean_value(X[i, j])
    return out

def fit_predict(train_features, train_labels, predict_features, task_spec):
    X_train = _stringify(train_features)
    X_pred = _stringify(predict_features)
    y = np.asarray(train_labels).ravel()

    try:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        X_train_enc = encoder.fit_transform(X_train)
        X_pred_enc = encoder.transform(X_pred)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse=False)
        X_train_enc = encoder.fit_transform(X_train)
        X_pred_enc = encoder.transform(X_pred)

    model = HistGradientBoostingClassifier(
        loss='log_loss',
        learning_rate=0.06,
        max_iter=400,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=42,
    )
    model.fit(X_train_enc, y)

    labels = model.predict(X_pred_enc)
    raw_proba = model.predict_proba(X_pred_enc)
    model_classes = list(model.classes_)

    if isinstance(task_spec, dict):
        class_labels = list(task_spec.get('class_labels', model_classes))
    else:
        class_labels = list(getattr(task_spec, 'class_labels', model_classes))

    probabilities = np.zeros((X_pred_enc.shape[0], len(class_labels)), dtype=float)
    for idx, cls in enumerate(class_labels):
        if cls in model_classes:
            probabilities[:, idx] = raw_proba[:, model_classes.index(cls)]

    return PredictionOutput(labels=labels, probabilities=probabilities)