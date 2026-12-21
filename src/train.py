"""Walk-forward tuning, holdout evaluation, and SHAP explanations:  python -m src.train

The model predicts log(price / reference_price), a correction to the last observed
price, so it must beat the "charge the last price" baseline to be worth using.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import shap
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

from src.features import feature_table

SEED = 42
RESULTS = Path(__file__).resolve().parents[1] / "results"
NON_FEATURES = ["ts", "price", "product_id"]


def make_model(params):
    return XGBRegressor(**params, objective="reg:absoluteerror", tree_method="hist",
                        random_state=SEED, n_jobs=4)


def fit(params, X, price):
    return make_model(params).fit(X, np.log(price / X["reference_price"]))


def predict(model, X):
    return X["reference_price"].to_numpy() * np.exp(model.predict(X))


def evaluate(actual, predicted, reference) -> dict:
    actual, predicted, reference = map(np.asarray, (actual, predicted, reference))
    error = np.abs(predicted - actual)
    moved = np.abs(actual / reference - 1) > 0.01
    direction = np.sign(predicted - reference)[moved] == np.sign(actual - reference)[moved]
    return {"n": len(actual), "mae": float(error.mean()),
            "median_ape": float(np.median(error / actual)),
            "within_5pct": float((error / actual <= 0.05).mean()),
            "within_10pct": float((error / actual <= 0.10).mean()),
            "n_price_moves": int(moved.sum()),
            "direction_accuracy_on_moves": float(direction.mean()) if moved.any() else None}


def median_seconds(fn, repeats=5) -> float:
    """Median of several runs: a single timing swings widely with machine load."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def tune(X, price, n_trials):
    folds = list(TimeSeriesSplit(n_splits=4).split(X))

    def objective(trial):
        params = dict(n_estimators=trial.suggest_int("n_estimators", 100, 400, step=50),
                      max_depth=trial.suggest_int("max_depth", 3, 9),
                      learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                      subsample=trial.suggest_float("subsample", 0.6, 1.0),
                      colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                      min_child_weight=trial.suggest_int("min_child_weight", 1, 30))
        errors = []
        for tr, va in folds:  # each fold trains on the past and validates on the future
            model = fit(params, X.iloc[tr], price.iloc[tr])
            p = predict(model, X.iloc[va])
            errors.append(np.mean(np.abs(np.log(p / price.iloc[va]))))
        return float(np.mean(errors))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def explain(model, X, table, n=3):
    explainer = shap.TreeExplainer(model)
    sample = X.sample(3000, random_state=SEED)
    importance = np.abs(explainer.shap_values(sample)).mean(axis=0)
    # Waterfalls for the holdout sales with the largest recommended change
    change = np.abs(predict(model, X) / X["reference_price"] - 1)
    known = X["prod_n_prior"] >= 5
    for rank, idx in enumerate(change[known].sort_values(ascending=False).index[:n], 1):
        shap.plots.waterfall(explainer(X.loc[[idx]])[0], show=False, max_display=10)
        plt.title(f"Reference R${X.at[idx, 'reference_price']:.2f} -> recommended "
                  f"R${predict(model, X.loc[[idx]])[0]:.2f} (sold at R${table.at[idx, 'price']:.2f})",
                  fontsize=10)
        plt.savefig(RESULTS / f"waterfall_{rank}.png", dpi=120, bbox_inches="tight")
        plt.close()
    top = np.argsort(importance)[::-1][:10]
    return [{"feature": X.columns[i], "mean_abs_shap": float(importance[i])} for i in top]


def main(n_trials):
    RESULTS.mkdir(exist_ok=True)
    table = feature_table(use_cache=False)

    X, price = table.drop(columns=NON_FEATURES), table["price"]
    cut = int(len(table) * 0.8)  # table is sorted by time
    Xtr, Xte, ptr, pte = X.iloc[:cut], X.iloc[cut:], price.iloc[:cut], price.iloc[cut:]
    params = tune(Xtr, ptr, n_trials)
    model = fit(params, Xtr, ptr)
    pred, ref = predict(model, Xte), Xte["reference_price"].to_numpy()

    seen = (Xte["prod_n_prior"] > 0).to_numpy()
    report = {"n_features": X.shape[1], "train_rows": cut, "test_rows": len(Xte),
              "test_start": str(table["ts"].iloc[cut]), "best_params": params, "results": {}}
    for name, mask in {"all_sales": np.ones(len(Xte), bool), "products_with_history": seen,
                       "seller_sold_product_before": (Xte["pair_n_prior"] > 0).to_numpy(),
                       "first_ever_sale": ~seen}.items():
        report["results"][name] = {
            "xgboost": evaluate(pte[mask], pred[mask], ref[mask]),
            "last_price_baseline": evaluate(pte[mask], ref[mask], ref[mask])}
        report["results"][name]["last_price_baseline"].pop("direction_accuracy_on_moves")
    build = median_seconds(lambda: feature_table(use_cache=False))
    load = median_seconds(feature_table)
    train = median_seconds(lambda: fit(params, Xtr, ptr))
    report["retraining_seconds"] = {"without_feature_cache": build + train,
                                    "with_feature_cache": load + train,
                                    "reduction": 1 - (load + train) / (build + train)}
    report["top_shap_features"] = explain(model, Xte, table)
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    main(parser.parse_args().trials)
