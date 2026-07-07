from src.metrics import rmse


def transpose(matrix):
    return [list(col) for col in zip(*matrix)]


def matmul(a, b):
    b_t = transpose(b)
    return [[sum(x * y for x, y in zip(row, col)) for col in b_t] for row in a]


def matvec(a, v):
    return [sum(x * y for x, y in zip(row, v)) for row in a]


def solve_linear_system(a, b):
    n = len(a)
    aug = [a[i][:] + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            aug[pivot][col] = 1e-12
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_value = aug[col][col]
        aug[col] = [v / pivot_value for v in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            aug[row] = [aug[row][j] - factor * aug[col][j] for j in range(n + 1)]
    return [row[-1] for row in aug]


class RidgeRegressor:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.weights = []

    def fit(self, x, y):
        x_t = transpose(x)
        xtx = matmul(x_t, x)
        xty = matvec(x_t, y)
        for i in range(len(xtx)):
            if i != 0:
                xtx[i][i] += self.alpha
        self.weights = solve_linear_system(xtx, xty)
        return self

    def predict(self, x):
        return matvec(x, self.weights)


def choose_ridge_alpha(x_train, y_train, alphas):
    split = max(12, int(len(x_train) * 0.82))
    split = min(split, len(x_train) - 4)
    inner_x, inner_y = x_train[:split], y_train[:split]
    valid_x, valid_y = x_train[split:], y_train[split:]
    best_alpha = alphas[0]
    best_score = float("inf")
    for alpha in alphas:
        model = RidgeRegressor(alpha).fit(inner_x, inner_y)
        score = rmse(valid_y, model.predict(valid_x))
        if score < best_score:
            best_alpha = alpha
            best_score = score
    return best_alpha
