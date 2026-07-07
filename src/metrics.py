import math


def mean(values):
    return sum(values) / len(values) if values else 0.0


def evaluate(y_true, y_pred):
    errors = [a - p for a, p in zip(y_true, y_pred)]
    abs_errors = [abs(e) for e in errors]
    squared_errors = [e * e for e in errors]
    baseline = mean(y_true)
    total_variance = sum((v - baseline) ** 2 for v in y_true)
    residual_variance = sum(squared_errors)
    return {
        "MAE": mean(abs_errors),
        "RMSE": math.sqrt(mean(squared_errors)),
        "MAPE": 100 * mean([abs((a - p) / a) for a, p in zip(y_true, y_pred) if abs(a) > 1e-9]),
        "R2": 1.0 - residual_variance / total_variance if total_variance > 1e-12 else 0.0,
    }


def rmse(y_true, y_pred):
    return evaluate(y_true, y_pred)["RMSE"]
