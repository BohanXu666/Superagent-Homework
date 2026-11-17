import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from superagent.contracts import PredictionOutput

def _as_frame(X):
    if isinstance(X, pd.DataFrame):
        df = X.copy()
    else:
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        df = pd.DataFrame(arr)
    df.columns = ['f' + str(i) for i in range(df.shape[1])]
    for c in df.columns:
        s = df[c].astype(object)
        s = s.where(pd.notna(s), 'MISSING')
        df[c] = s.astype(str)
    return df

def fit_predict(train_features, train_labels, predict_features, task_spec):
    X_train = _as_frame(train_features)
    X_pred = _as_frame(predict_features)
    y = np.asarray(train_labels).ravel()
    try:
        enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        enc = OneHotEncoder(handle_unknown='ignore', sparse=False)
    X_train_enc = enc.fit_transform(X_train)
    X_pred_enc = enc.transform(X_pred)
    model = RandomForestClassifier(
        n_estimators=600,
        max_depth=None,
        min_samples_leaf=2,
        max_features='sqrt',
        n_jobs=-1,
        random_state=42,
        class_weight=None
    )
    model.fit(X_train_enc, y)
    labels = model.predict(X_pred_enc)
    probs = model.predict_proba(X_pred_enc)
    classes = list(model.classes_)
    if isinstance(task_spec, dict):
        class_labels = task_spec.get('class_labels', classes)
    else:
        class_labels = getattr(task_spec, 'class_labels', classes)
    class_labels = list(class_labels)
    out_probs = np.zeros((len(labels), len(class_labels)), dtype=float)
    for j, cl in enumerate(class_labels):
        if cl in classes:
            out_probs[:, j] = probs[:, classes.index(cl)]
    return PredictionOutput(labels=labels.tolist(), probabilities=out_probs.tolist())