import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from superagent.contracts import PredictionOutput


def _as_2d_object(x):
    arr = np.asarray(x, dtype=object)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def fit_predict(train_features, train_labels, predict_features, task_spec):
    X_train = _as_2d_object(train_features)
    X_pred = _as_2d_object(predict_features)
    y = np.asarray(train_labels).ravel()

    imputer = SimpleImputer(strategy='constant', fill_value='__MISSING__')
    X_train_imp = imputer.fit_transform(X_train)
    X_pred_imp = imputer.transform(X_pred)

    encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    X_train_enc = encoder.fit_transform(X_train_imp)
    X_pred_enc = encoder.transform(X_pred_imp)

    # Shift so unknown category becomes 0 and known categories are positive integers.
    X_train_enc = (X_train_enc + 1).astype(np.int32)
    X_pred_enc = (X_pred_enc + 1).astype(np.int32)

    n_features = X_train_enc.shape[1]
    try:
        model = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=42,
            categorical_features=np.ones(n_features, dtype=bool),
        )
        model.fit(X_train_enc, y)
    except TypeError:
        model = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=42,
        )
        model.fit(X_train_enc, y)

    raw_proba = model.predict_proba(X_pred_enc)
    model_classes = list(model.classes_)

    if isinstance(task_spec, dict):
        class_labels = task_spec.get('class_labels', [0, 1])
    else:
        class_labels = getattr(task_spec, 'class_labels', [0, 1])
    class_labels = list(class_labels)

    proba = np.zeros((X_pred_enc.shape[0], len(class_labels)), dtype=float)
    for i, c in enumerate(class_labels):
        if c in model_classes:
            proba[:, i] = raw_proba[:, model_classes.index(c)]

    labels = np.asarray(class_labels)[np.argmax(proba, axis=1)]
    return PredictionOutput(labels=labels, probabilities=proba)