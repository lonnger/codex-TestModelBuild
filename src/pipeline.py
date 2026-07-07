import argparse
from pathlib import Path

from src.data import generate_business_series
from src.features import build_supervised_rows, split_time_ordered, standardize_train_test, transform_with_stats
from src.gbdt import GBDTRegressor
from src.io_utils import ensure_dir, load_config, read_json, write_csv, write_json
from src.linear import RidgeRegressor, choose_ridge_alpha
from src.metrics import evaluate
from src.report import build_report
from src.validation import choose_gbdt_params
from src.visualization import save_forecast_svg, save_importance_svg


ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "default.json"


def _output_path(config):
    return ROOT / config["output_dir"]


def _baseline_last_value(x_test, y_test, feature_names):
    lag_index = feature_names.index("lag_1")
    return [row[lag_index] for row in x_test]


def _save_dataset(path, raw_rows):
    fieldnames = ["t", "price_index", "competitor_pressure", "campaign", "holiday", "stock_risk", "regime", "demand"]
    rows = []
    for row in raw_rows:
        rows.append({key: round(value, 5) if isinstance(value, float) else value for key, value in row.items()})
    write_csv(path, fieldnames, rows)


def run_train(config):
    out_dir = _output_path(config)
    ensure_dir(out_dir)

    raw_rows = generate_business_series(config["n_samples"], config["seed"])
    x, y, feature_names, times = build_supervised_rows(raw_rows, config["max_lag"])
    x_train, y_train, train_times, x_test, y_test, test_times = split_time_ordered(x, y, times, config["train_ratio"])
    x_train_s, x_test_s, means, scales = standardize_train_test(x_train, x_test)

    ridge_alpha = choose_ridge_alpha(x_train_s, y_train, config["ridge_alphas"])
    ridge = RidgeRegressor(ridge_alpha).fit(x_train_s, y_train)
    ridge_pred = ridge.predict(x_test_s)

    best_gbdt_params, validation_history = choose_gbdt_params(x_train, y_train, config["gbdt_grid"], config["seed"])
    gbdt = GBDTRegressor(seed=config["seed"], **best_gbdt_params).fit(x_train, y_train)
    gbdt_pred = gbdt.predict(x_test)
    baseline_pred = _baseline_last_value(x_test, y_test, feature_names)

    metrics_by_model = {
        "LastValue": evaluate(y_test, baseline_pred),
        "Ridge": evaluate(y_test, ridge_pred),
        "GBDT": evaluate(y_test, gbdt_pred),
    }
    importances = sorted(
        ((feature_names[index], gain) for index, gain in gbdt.feature_importances_.items()),
        key=lambda item: item[1],
        reverse=True,
    )

    _save_dataset(out_dir / "dataset.csv", raw_rows)
    write_csv(
        out_dir / "predictions.csv",
        ["t", "actual", "last_value", "ridge", "gbdt", "gbdt_error"],
        [
            {
                "t": t,
                "actual": round(actual, 5),
                "last_value": round(last, 5),
                "ridge": round(ridge_value, 5),
                "gbdt": round(gbdt_value, 5),
                "gbdt_error": round(actual - gbdt_value, 5),
            }
            for t, actual, last, ridge_value, gbdt_value in zip(test_times, y_test, baseline_pred, ridge_pred, gbdt_pred)
        ],
    )
    write_csv(
        out_dir / "metrics.csv",
        ["model", "MAE", "RMSE", "MAPE", "R2"],
        [
            {"model": name, **{key: round(value, 6) for key, value in metrics.items()}}
            for name, metrics in metrics_by_model.items()
        ],
    )
    write_csv(
        out_dir / "feature_importance.csv",
        ["feature", "gain"],
        [{"feature": name, "gain": round(value, 6)} for name, value in importances],
    )

    save_forecast_svg(out_dir / "forecast.svg", test_times, y_test, ridge_pred, gbdt_pred)
    save_importance_svg(out_dir / "feature_importance.svg", importances)
    (out_dir / "report.md").write_text(
        build_report(metrics_by_model, ridge_alpha, best_gbdt_params, validation_history, importances, gbdt.training_rmse),
        encoding="utf-8",
    )
    write_json(
        out_dir / "model.json",
        {
            "feature_names": feature_names,
            "max_lag": config["max_lag"],
            "means": means,
            "scales": scales,
            "ridge_alpha": ridge_alpha,
            "ridge_weights": ridge.weights,
            "gbdt": gbdt.to_dict(feature_names),
        },
    )

    print("Training finished.")
    print(f"Outputs: {out_dir}")
    for name, metrics in metrics_by_model.items():
        print(f"{name}: RMSE={metrics['RMSE']:.3f}, MAE={metrics['MAE']:.3f}, MAPE={metrics['MAPE']:.2f}%")


def run_predict(config):
    out_dir = _output_path(config)
    model_path = out_dir / "model.json"
    if not model_path.exists():
        run_train(config)
        return
    model_data = read_json(model_path)
    raw_rows = generate_business_series(config["n_samples"], config["seed"])
    x, y, feature_names, times = build_supervised_rows(raw_rows, config["max_lag"])
    _, _, _, x_test, y_test, test_times = split_time_ordered(x, y, times, config["train_ratio"])

    ridge = RidgeRegressor(model_data["ridge_alpha"])
    ridge.weights = model_data["ridge_weights"]
    ridge_pred = ridge.predict(transform_with_stats(x_test, model_data["means"], model_data["scales"]))

    gbdt = GBDTRegressor.from_dict(model_data["gbdt"])
    gbdt_pred = gbdt.predict(x_test)
    baseline_pred = _baseline_last_value(x_test, y_test, feature_names)

    write_csv(
        out_dir / "predictions_from_saved_model.csv",
        ["t", "actual", "last_value", "ridge", "gbdt", "gbdt_error"],
        [
            {
                "t": t,
                "actual": round(actual, 5),
                "last_value": round(last, 5),
                "ridge": round(ridge_value, 5),
                "gbdt": round(gbdt_value, 5),
                "gbdt_error": round(actual - gbdt_value, 5),
            }
            for t, actual, last, ridge_value, gbdt_value in zip(test_times, y_test, baseline_pred, ridge_pred, gbdt_pred)
        ],
    )
    print(f"Loaded model from: {model_path}")
    print(f"GBDT trees: {len(model_data['gbdt']['trees'])}")
    print(f"Feature count: {len(model_data['feature_names'])}")
    print(f"Prediction file: {out_dir / 'predictions_from_saved_model.csv'}")


def run_explain(config):
    out_dir = _output_path(config)
    model_path = out_dir / "model.json"
    if not model_path.exists():
        run_train(config)
    model_data = read_json(model_path)
    gbdt = model_data["gbdt"]
    feature_names = model_data["feature_names"]
    importances = sorted(
        ((feature_names[int(index)], gain) for index, gain in gbdt.get("feature_importances", {}).items()),
        key=lambda item: item[1],
        reverse=True,
    )
    print("GBDT explanation")
    print("Initial prediction is the training target mean; each tree fits current residuals.")
    print("Top features:")
    for name, value in importances[:10]:
        print(f"- {name}: {value:.3f}")
    print(f"Report: {out_dir / 'report.md'}")


def main():
    parser = argparse.ArgumentParser(description="Pure Python GBDT forecasting project")
    parser.add_argument("command", nargs="?", default="train", choices=["train", "predict", "explain"])
    parser.add_argument("--config", default=str(CONFIG_PATH))
    args = parser.parse_args()

    config = load_config(args.config)
    if args.command == "train":
        run_train(config)
    elif args.command == "predict":
        run_predict(config)
    else:
        run_explain(config)
