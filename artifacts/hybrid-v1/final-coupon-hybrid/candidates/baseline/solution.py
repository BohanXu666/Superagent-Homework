from superagent.models import make_baseline
def fit(X_train, y_train, task_spec, seed):
    model = make_baseline('linear', seed=seed, **{})
    return model.fit(X_train, y_train)
