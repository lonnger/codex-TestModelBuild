from src.gbdt import GBDTRegressor
from src.metrics import rmse


def choose_gbdt_params(x_train, y_train, grid, seed):
    best_params = grid[0]
    best_score = float("inf")
    history = []
    folds = [
        (0.50, 0.66),
        (0.62, 0.78),
        (0.74, 0.90),
    ]

    for params in grid:
        scores = []
        for train_end_ratio, valid_end_ratio in folds:
            train_end = max(20, int(len(x_train) * train_end_ratio))
            valid_end = max(train_end + 8, int(len(x_train) * valid_end_ratio))
            valid_end = min(valid_end, len(x_train))
            if valid_end <= train_end:
                continue
            model = GBDTRegressor(seed=seed, **params).fit(x_train[:train_end], y_train[:train_end])
            score = rmse(y_train[train_end:valid_end], model.predict(x_train[train_end:valid_end]))
            scores.append(score)
        avg_score = sum(scores) / len(scores)
        record = dict(params)
        record["validation_rmse"] = avg_score
        history.append(record)
        if avg_score < best_score:
            best_score = avg_score
            best_params = params

    return best_params, history
