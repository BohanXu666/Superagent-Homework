from superagent.models import make_baseline
def fit(X_train, y_train, task_spec, seed):
    model = make_baseline('catboost', seed=seed, **{'iterations': 600, 'depth': 6, 'learning_rate': 0.05, 'l2_leaf_reg': 3})
    return model.fit(X_train, y_train)
