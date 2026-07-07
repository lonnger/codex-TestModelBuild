import random

from src.tree import RegressionTree, TreeNode


def _mean(values):
    return sum(values) / len(values) if values else 0.0


class GBDTRegressor:
    def __init__(self, n_estimators=60, learning_rate=0.05, max_depth=3, min_samples_leaf=5, subsample=1.0, seed=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.seed = seed
        self.init_value = 0.0
        self.trees = []
        self.training_rmse = []
        self.feature_importances_ = {}

    def fit(self, x, y):
        rng = random.Random(self.seed)
        self.init_value = _mean(y)
        pred = [self.init_value] * len(y)
        self.trees = []
        self.training_rmse = []
        self.feature_importances_ = {}

        for _ in range(self.n_estimators):
            residuals = [target - current for target, current in zip(y, pred)]
            fit_x, fit_y = x, residuals
            if 0 < self.subsample < 1.0:
                sample_size = max(self.min_samples_leaf * 2, int(len(x) * self.subsample))
                indices = sorted(rng.sample(range(len(x)), min(sample_size, len(x))))
                fit_x = [x[i] for i in indices]
                fit_y = [residuals[i] for i in indices]

            tree = RegressionTree(self.max_depth, self.min_samples_leaf).fit(fit_x, fit_y)
            update = tree.predict(x)
            pred = [current + self.learning_rate * delta for current, delta in zip(pred, update)]
            self.trees.append(tree)
            self.training_rmse.append((sum((target - current) ** 2 for target, current in zip(y, pred)) / len(y)) ** 0.5)

            for index, gain in tree.importances.items():
                self.feature_importances_[index] = self.feature_importances_.get(index, 0.0) + gain
        return self

    def predict(self, x):
        pred = [self.init_value] * len(x)
        for tree in self.trees:
            update = tree.predict(x)
            pred = [current + self.learning_rate * delta for current, delta in zip(pred, update)]
        return pred

    def params(self):
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "subsample": self.subsample,
            "seed": self.seed,
        }

    def to_dict(self, feature_names):
        return {
            "type": "GBDTRegressor",
            "params": self.params(),
            "init_value": self.init_value,
            "feature_names": feature_names,
            "training_rmse": self.training_rmse,
            "feature_importances": self.feature_importances_,
            "trees": [tree.root.to_dict() for tree in self.trees],
        }

    @staticmethod
    def from_dict(data):
        params = data["params"]
        model = GBDTRegressor(**params)
        model.init_value = data["init_value"]
        model.training_rmse = data.get("training_rmse", [])
        model.feature_importances_ = {int(k): v for k, v in data.get("feature_importances", {}).items()}
        model.trees = []
        for tree_data in data["trees"]:
            tree = RegressionTree(model.max_depth, model.min_samples_leaf)
            tree.root = TreeNode.from_dict(tree_data)
            model.trees.append(tree)
        return model
