import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from superagent.contracts import PredictionOutput


def fit_predict(train_features, train_labels, predict_features, task_spec):
    cols = [f"feature_{i}" for i in range(21)]

    def to_df(x):
        if isinstance(x, pd.DataFrame):
            df = x.copy()
            if list(df.columns) != cols:
                df = df.iloc[:, :21]
                df.columns = cols
        else:
            arr = np.asarray(x)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            df = pd.DataFrame(arr, columns=cols)
        return df

    train_df = to_df(train_features)
    pred_df = to_df(predict_features)

    num_cols = [
        "feature_0", "feature_5", "feature_7", "feature_16",
        "feature_17", "feature_18", "feature_19", "feature_20",
    ]
    cat_cols = [c for c in cols if c not in num_cols]

    for c in num_cols:
        train_df[c] = pd.to_numeric(train_df[c], errors="coerce")
        pred_df[c] = pd.to_numeric(pred_df[c], errors="coerce")

    for c in cat_cols:
        train_df[c] = train_df[c].where(train_df[c].notna(), "MISSING").astype(str)
        pred_df[c] = pred_df[c].where(pred_df[c].notna(), "MISSING").astype(str)

    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            ("cat", ohe, cat_cols),
        ],
        remainder="drop",
    )

    clf = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    )

    model = Pipeline([("pre", pre), ("clf", clf)])
    y = np.asarray(train_labels).ravel()
    model.fit(train_df, y)

    labels = model.predict(pred_df)
    proba = model.predict_proba(pred_df)

    if isinstance(task_spec, dict):
        class_labels = list(task_spec.get("class_labels", [0, 1]))
    else:
        class_labels = list(getattr(task_spec, "class_labels", [0, 1]))

    model_classes = list(model.named_steps["clf"].classes_)
    out_proba = np.zeros((len(labels), len(class_labels)), dtype=float)
    for j, cl in enumerate(class_labels):
        if cl in model_classes:
            out_proba[:, j] = proba[:, model_classes.index(cl)]

    return PredictionOutput(labels=labels, probabilities=out_proba)
