from superagent.models import make_baseline
def fit(X_train, y_train, task_spec, seed):
    model = make_baseline('pair_linear', seed=seed, **{'C': 0.5, 'max_features': 20000, 'min_df': 2, 'ngram_range': (1, 2)})
    return model.fit(X_train, y_train)
