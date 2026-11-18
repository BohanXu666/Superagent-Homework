from superagent.models import make_baseline
def fit(X_train, y_train, task_spec, seed):
    model = make_baseline('extra_trees', seed=seed, **{'n_estimators': 500, 'min_samples_leaf': 2, 'max_depth': 20})
    return model.fit(X_train, y_train)
