"""Generic supervised building blocks, selected by feature properties, never task identity."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC


def validate_parameters(family, params):
    allowed = {"linear": {"C", "max_features", "min_df", "ngram_range"}, "svm": {"C", "gamma"},
               "extra_trees": {"n_estimators", "min_samples_leaf", "max_depth"},
               "forest": {"n_estimators", "min_samples_leaf", "max_depth"},
               "hist": {"max_iter", "max_leaf_nodes", "learning_rate", "l2_regularization"},
               "catboost": {"iterations", "depth", "learning_rate", "l2_leaf_reg"},
               "pair_linear": {"C", "max_features", "min_df", "ngram_range"}}
    if family not in allowed or not isinstance(params, dict) or set(params) - allowed[family]:
        raise ValueError("Unknown family or unsupported parameter")
    limits = {"C": (1e-4, 1000), "max_features": (100, 50000), "min_df": (1, 10),
              "n_estimators": (50, 800), "min_samples_leaf": (1, 40), "max_depth": (1, 30),
              "max_iter": (50, 600), "max_leaf_nodes": (3, 63), "learning_rate": (.005, 1), "l2_regularization": (0, 100),
              "iterations": (50, 800), "depth": (2, 10), "l2_leaf_reg": (0, 30)}
    params = dict(params)
    for k, v in params.items():
        if k == "ngram_range":
            if not isinstance(v, (tuple, list)) or len(v) != 2 or not all(type(i) is int for i in v) or not 1 <= v[0] <= v[1] <= 3:
                raise ValueError("ngram_range must contain two ordered integers within [1,3]")
            params[k] = tuple(v)
        elif k == "gamma":
            if v not in ["scale", "auto"] and not (isinstance(v, (int, float)) and 1e-6 <= v <= 10):
                raise ValueError("Invalid gamma")
        elif k == "max_depth" and v is None:
            continue
        elif k in limits and (isinstance(v, bool) or not isinstance(v, (int, float)) or not limits[k][0] <= v <= limits[k][1]):
            raise ValueError(f"Parameter {k} outside supported development resource bounds")
    return params


def fill_text(x):
    return pd.Series(x).fillna("").astype(str).to_numpy()


class FrameEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, max_features=12000, ngram_range=(1, 2), min_df=2):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df

    def fit(self, X, y=None):
        self.numeric_, self.text_, self.categorical_ = [], [], []
        for c in X:
            values = X[c].dropna()
            numeric_fraction = pd.to_numeric(values, errors="coerce").notna().mean() if len(values) else 0
            if pd.api.types.is_numeric_dtype(X[c]) or numeric_fraction > .95:
                self.numeric_.append(c)
            elif len(values) and values.astype(str).str.len().mean() > 30 and values.nunique() / len(values) > .2:
                self.text_.append(c)
            else:
                self.categorical_.append(c)
        transforms = []
        if self.numeric_:
            transforms.append(("numeric", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                                                     ("scale", StandardScaler(with_mean=False))]), self.numeric_))
        if self.categorical_:
            transforms.append(("category", OneHotEncoder(handle_unknown="ignore", min_frequency=2), self.categorical_))
        for i, c in enumerate(self.text_):
            transforms.append((f"text_{i}", Pipeline([("fill", FunctionTransformer(fill_text)),
                ("tfidf", TfidfVectorizer(max_features=self.max_features, ngram_range=self.ngram_range, min_df=self.min_df))]), c))
        self.encoder_ = ColumnTransformer(transforms)
        self.encoder_.fit(self._normalize(X), y)
        return self

    def _normalize(self, X):
        X = X.copy()
        for c in self.numeric_:
            X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        for c in self.categorical_:
            X[c] = X[c].fillna("__MISSING__").astype(str)
        return X

    def transform(self, X):
        return self.encoder_.transform(self._normalize(X))


class OrdinalFrame(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.numeric_ = [c for c in X if pd.api.types.is_numeric_dtype(X[c]) or pd.to_numeric(X[c].dropna(), errors="coerce").notna().mean() > .95]
        self.categorical_ = [c for c in X if c not in self.numeric_]
        self.ordinal_ = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        if self.categorical_:
            self.ordinal_.fit(X[self.categorical_].fillna("__MISSING__").astype(str))
        self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        self.imputer_.fit(self._array(X))
        return self

    def _array(self, X):
        values = []
        if self.numeric_:
            values.append(X[self.numeric_].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy())
        if self.categorical_:
            values.append(self.ordinal_.transform(X[self.categorical_].fillna("__MISSING__").astype(str)))
        return np.hstack(values)

    def transform(self, X):
        return self.imputer_.transform(self._array(X))


class PairDifference(BaseEstimator, TransformerMixin):
    def __init__(self, max_features=20000, min_df=2, ngram_range=(1, 2)):
        self.max_features, self.min_df, self.ngram_range = max_features, min_df, ngram_range

    def fit(self, X, y=None):
        if X.shape[1] != 2:
            raise ValueError("pair_linear requires exactly two comparable text columns")
        if y is not None and len(np.unique(y)) != 2:
            raise ValueError("pair_linear requires a binary comparative outcome")
        self.columns_ = list(X.columns)
        self.vectorizer_ = TfidfVectorizer(max_features=self.max_features, min_df=self.min_df, ngram_range=self.ngram_range)
        self.vectorizer_.fit(pd.concat([X[c].fillna("").astype(str) for c in self.columns_]))
        return self

    def transform(self, X):
        first, second = [self.vectorizer_.transform(X[c].fillna("").astype(str)) for c in self.columns_]
        return first - second


class NativeCatClassifier(BaseEstimator):
    def __init__(self, iterations=350, depth=6, learning_rate=.07, l2_leaf_reg=3, seed=0):
        self.iterations, self.depth, self.learning_rate = iterations, depth, learning_rate
        self.l2_leaf_reg, self.seed = l2_leaf_reg, seed

    def _normalize(self, X):
        X = X.copy()
        for c in X:
            if c in self.categorical_:
                X[c] = X[c].fillna("__MISSING__").astype(str)
            else:
                X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan).astype(float)
        return X

    def fit(self, X, y):
        from catboost import CatBoostClassifier
        self.categorical_ = [c for c in X if not pd.api.types.is_numeric_dtype(X[c]) and
                             not pd.to_numeric(X[c].dropna(), errors="coerce").notna().mean() > .95]
        self.model_ = CatBoostClassifier(iterations=self.iterations, depth=self.depth, learning_rate=self.learning_rate,
                                        l2_leaf_reg=self.l2_leaf_reg, random_seed=self.seed, thread_count=2,
                                        allow_writing_files=False, verbose=False)
        self.model_.fit(self._normalize(X), y, cat_features=self.categorical_)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(self._normalize(X))).reshape(-1)

    def predict_proba(self, X):
        return self.model_.predict_proba(self._normalize(X))


def make_baseline(family="linear", seed=0, **kwargs):
    encoder_keys = {k: kwargs.pop(k) for k in list(kwargs) if k in {"max_features", "ngram_range", "min_df"}}
    if family == "linear":
        estimator = LogisticRegression(C=kwargs.pop("C", 1.0), max_iter=1500, random_state=seed, **kwargs)
    elif family == "extra_trees":
        estimator = ExtraTreesClassifier(n_estimators=kwargs.pop("n_estimators", 250), n_jobs=2, random_state=seed, **kwargs)
    elif family == "forest":
        estimator = RandomForestClassifier(n_estimators=kwargs.pop("n_estimators", 200), n_jobs=2, random_state=seed, **kwargs)
    elif family == "svm":
        estimator = SVC(C=kwargs.pop("C", 1.0), probability=True, random_state=seed, **kwargs)
    elif family == "hist":
        return Pipeline([("encode", OrdinalFrame()), ("model", HistGradientBoostingClassifier(random_state=seed, **kwargs))])
    elif family == "pair_linear":
        return Pipeline([("encode", PairDifference(**encoder_keys)),
                         ("model", LogisticRegression(max_iter=1500, fit_intercept=False, random_state=seed, **kwargs))])
    elif family == "catboost":
        return NativeCatClassifier(seed=seed, **kwargs)
    else:
        raise ValueError(f"Unknown generic family: {family}")
    return Pipeline([("encode", FrameEncoder(**encoder_keys)), ("model", estimator)])
