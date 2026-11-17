import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from superagent.contracts import PredictionOutput


def fit_predict(train_features, train_labels, predict_features, task_spec):
    X_train = np.asarray(train_features, dtype=object)
    X_pred = np.asarray(predict_features, dtype=object)
    y = np.asarray(train_labels).astype(int).ravel()
    n_features = X_train.shape[1]

    def is_missing(v):
        if v is None:
            return True
        if isinstance(v, (float, np.floating)) and np.isnan(v):
            return True
        if isinstance(v, str) and v.strip() == '':
            return True
        return False

    X_train_str = np.empty_like(X_train, dtype=object)
    X_pred_str = np.empty_like(X_pred, dtype=object)
    missing_train = []
    missing_pred = []

    for j in range(n_features):
        col_tr = X_train[:, j]
        col_pr = X_pred[:, j]
        m_tr = np.array([is_missing(v) for v in col_tr], dtype=bool)
        m_pr = np.array([is_missing(v) for v in col_pr], dtype=bool)
        X_train_str[:, j] = np.where(m_tr, '__MISSING__', col_tr).astype(str)
        X_pred_str[:, j] = np.where(m_pr, '__MISSING__', col_pr).astype(str)
        if m_tr.any() or m_pr.any():
            missing_train.append(m_tr.astype(np.float32))
            missing_pred.append(m_pr.astype(np.float32))

    try:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown='ignore', sparse=False, dtype=np.float32)

    Xtr = encoder.fit_transform(X_train_str)
    Xpr = encoder.transform(X_pred_str)

    if missing_train:
        Xtr = np.hstack([Xtr, np.column_stack(missing_train)])
        Xpr = np.hstack([Xpr, np.column_stack(missing_pred)])

    clf = HistGradientBoostingClassifier(
        loss='log_loss',
        learning_rate=0.05,
        max_iter=400,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=30,
        random_state=42,
    )
    clf.fit(Xtr, y)

    raw_proba = clf.predict_proba(Xpr)
    classes = list(clf.classes_)
    proba = np.zeros((Xpr.shape[0], 2), dtype=np.float64)
    for i, c in enumerate(classes):
        proba[:, int(c)] = raw_proba[:, i]

    labels = np.argmax(proba, axis=1).astype(int)
    return PredictionOutput(labels=labels, probabilities=proba)
