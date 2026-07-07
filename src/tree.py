class TreeNode:
    def __init__(self, value, feature_index=None, threshold=None, left=None, right=None, gain=0.0):
        self.value = value
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.gain = gain

    @property
    def is_leaf(self):
        return self.feature_index is None

    def predict_one(self, row):
        if self.is_leaf:
            return self.value
        if row[self.feature_index] <= self.threshold:
            return self.left.predict_one(row)
        return self.right.predict_one(row)

    def to_dict(self):
        if self.is_leaf:
            return {"value": self.value}
        return {
            "value": self.value,
            "feature_index": self.feature_index,
            "threshold": self.threshold,
            "gain": self.gain,
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
        }

    @staticmethod
    def from_dict(data):
        if "feature_index" not in data:
            return TreeNode(data["value"])
        return TreeNode(
            data["value"],
            data["feature_index"],
            data["threshold"],
            TreeNode.from_dict(data["left"]),
            TreeNode.from_dict(data["right"]),
            data.get("gain", 0.0),
        )


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _sse(values):
    if not values:
        return 0.0
    mu = _mean(values)
    return sum((v - mu) ** 2 for v in values)


def _sse_from_stats(total, total_sq, count):
    if count <= 0:
        return 0.0
    return total_sq - (total * total) / count


class RegressionTree:
    def __init__(self, max_depth=3, min_samples_leaf=5, min_gain=1e-7):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_gain = min_gain
        self.root = None
        self.importances = {}

    def fit(self, x, y):
        self.importances = {}
        self.root = self._build(x, y, depth=0)
        return self

    def predict(self, x):
        return [self.root.predict_one(row) for row in x]

    def _build(self, x, y, depth):
        node_value = _mean(y)
        if depth >= self.max_depth or len(y) < self.min_samples_leaf * 2 or _sse(y) < 1e-12:
            return TreeNode(node_value)

        split = self._best_split(x, y)
        if split is None or split["gain"] <= self.min_gain:
            return TreeNode(node_value)

        feature_index = split["feature_index"]
        threshold = split["threshold"]
        left_x, left_y, right_x, right_y = [], [], [], []
        for row, target in zip(x, y):
            if row[feature_index] <= threshold:
                left_x.append(row)
                left_y.append(target)
            else:
                right_x.append(row)
                right_y.append(target)

        self.importances[feature_index] = self.importances.get(feature_index, 0.0) + split["gain"]
        return TreeNode(
            node_value,
            feature_index,
            threshold,
            self._build(left_x, left_y, depth + 1),
            self._build(right_x, right_y, depth + 1),
            split["gain"],
        )

    def _best_split(self, x, y):
        parent_sse = _sse(y)
        best = None
        n_features = len(x[0])
        total_sum = sum(y)
        total_sq = sum(v * v for v in y)

        for feature_index in range(n_features):
            pairs = sorted((row[feature_index], target) for row, target in zip(x, y))
            left_sum = 0.0
            left_sq = 0.0
            for i in range(1, len(pairs)):
                value, target = pairs[i - 1]
                left_sum += target
                left_sq += target * target
                left_count = i
                right_count = len(pairs) - i
                if left_count < self.min_samples_leaf or right_count < self.min_samples_leaf:
                    continue
                next_value = pairs[i][0]
                if value == next_value:
                    continue
                right_sum = total_sum - left_sum
                right_sq = total_sq - left_sq
                gain = parent_sse - _sse_from_stats(left_sum, left_sq, left_count) - _sse_from_stats(right_sum, right_sq, right_count)
                if best is None or gain > best["gain"]:
                    best = {
                        "feature_index": feature_index,
                        "threshold": (value + next_value) / 2,
                        "gain": gain,
                    }
        return best
