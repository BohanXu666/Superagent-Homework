import numpy as np
import pandas as pd
import pytest

from superagent.models import make_baseline, validate_parameters


@pytest.mark.parametrize("family", ["linear", "svm", "hist", "extra_trees", "catboost"])
def test_mixed_features_unknown_categories_and_noncontiguous_labels(family):
    if family == "catboost":
        pytest.importorskip("catboost")
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"value": rng.normal(size=100), "category": ["a", "b"] * 50})
    X.loc[0:3, "category"] = None
    y = np.where(X.value > 0, 5, 2)
    model = make_baseline(family).fit(X, y)
    new = pd.DataFrame({"value": [1., -1.], "category": ["unseen", None]})
    assert model.predict(new).tolist() == [5, 2]
    p = model.predict_proba(new)
    assert p.shape == (2, 2) and np.allclose(p.sum(axis=1), 1)


def test_comparative_text_model_obeys_reversal_symmetry():
    X = pd.DataFrame({"left": ["excellent interesting article", "boring dull article"] * 15,
                      "right": ["boring dull article", "excellent interesting article"] * 15})
    model = make_baseline("pair_linear").fit(X, np.array(["left_wins", "right_wins"] * 15))
    swapped = X.iloc[:, ::-1].copy()
    swapped.columns = X.columns
    first, second = model.predict_proba(X), model.predict_proba(swapped)
    assert np.allclose(first[:, 1] + second[:, 1], 1)


def test_portfolio_resource_limits_reject_unbounded_runs():
    with pytest.raises(ValueError):
        validate_parameters("forest", {"n_estimators": 1000000})
    with pytest.raises(ValueError):
        validate_parameters("linear", {"ngram_range": [2, 1]})
