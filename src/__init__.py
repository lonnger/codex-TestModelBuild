"""Pure Python forecasting project with ridge and GBDT models.

The package initializer intentionally exposes the main model classes so
examples and tests can import them from ``src`` without reaching into module
internals.
"""

from src.gbdt import GBDTRegressor
from src.linear import RidgeRegressor
from src.tree import RegressionTree

__all__ = ["GBDTRegressor", "RegressionTree", "RidgeRegressor"]
