import math


def _mean(values):
    return sum(values) / len(values)


def _stdev(values):
    if len(values) <= 1:
        return 0.0
    mu = _mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / (len(values) - 1))


def build_supervised_rows(raw_rows, max_lag):
    values = [row["demand"] for row in raw_rows]
    feature_rows = []
    targets = []
    times = []

    for t in range(max_lag, len(raw_rows)):
        row = raw_rows[t]
        time = t / len(raw_rows)
        lag_values = [values[t - lag] for lag in range(1, max_lag + 1)]
        roll_3 = lag_values[:3]
        roll_7 = lag_values[:7]
        month_sin = math.sin(2 * math.pi * t / 30)
        month_cos = math.cos(2 * math.pi * t / 30)
        week_sin = math.sin(2 * math.pi * t / 7)
        week_cos = math.cos(2 * math.pi * t / 7)
        post_break = max(t - int(len(raw_rows) * 0.58), 0) / len(raw_rows)

        features = {
            "bias": 1.0,
            "time": time,
            "time_squared": time * time,
            "post_break": post_break,
            "post_break_squared": post_break * post_break,
            "month_sin": month_sin,
            "month_cos": month_cos,
            "week_sin": week_sin,
            "week_cos": week_cos,
            "price_index": row["price_index"],
            "competitor_pressure": row["competitor_pressure"],
            "campaign": row["campaign"],
            "holiday": row["holiday"],
            "stock_risk": row["stock_risk"],
            "regime": row["regime"],
            "rolling_mean_3": _mean(roll_3),
            "rolling_std_3": _stdev(roll_3),
            "rolling_mean_7": _mean(roll_7),
            "rolling_std_7": _stdev(roll_7),
            "lag1_x_month_sin": lag_values[0] * month_sin,
            "campaign_x_month_peak": row["campaign"] * max(0.0, month_sin),
            "price_x_competition": row["price_index"] * row["competitor_pressure"],
        }
        for i, value in enumerate(lag_values, start=1):
            features[f"lag_{i}"] = value

        feature_rows.append(features)
        targets.append(values[t])
        times.append(t)

    feature_names = list(feature_rows[0].keys())
    matrix = [[features[name] for name in feature_names] for features in feature_rows]
    return matrix, targets, feature_names, times


def split_time_ordered(x, y, times, train_ratio):
    split = int(len(x) * train_ratio)
    return (
        x[:split],
        y[:split],
        times[:split],
        x[split:],
        y[split:],
        times[split:],
    )


def standardize_train_test(x_train, x_test):
    cols = len(x_train[0])
    means = [0.0] * cols
    scales = [1.0] * cols

    for j in range(1, cols):
        column = [row[j] for row in x_train]
        means[j] = _mean(column)
        scales[j] = _stdev(column) or 1.0

    def transform(rows):
        return [[row[0]] + [(row[j] - means[j]) / scales[j] for j in range(1, cols)] for row in rows]

    return transform(x_train), transform(x_test), means, scales


def transform_with_stats(rows, means, scales):
    return [[row[0]] + [(row[j] - means[j]) / scales[j] for j in range(1, len(row))] for row in rows]
